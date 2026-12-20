"""The nine volume-estimation variants (A through I).

These variants exercise the legacy ray-based experimental volume estimator.
They do not implement or replace the active production diameter/thickness
volume calculation.

Predictions contains only model depth and segmentation outputs. Independent
camera calibration stays on Item and is transformed to the exact pixel grid
used by each experimental depth map.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from vision_service.inference.volume import estimate_volume_cm3

from benchmarks.ablation.base import Item
from benchmarks.ablation.perturbations import erode_mask, scale_depth


@dataclass
class Predictions:
    """Predicted depth and segmentation mask, without camera calibration."""

    depth_map: np.ndarray
    mask: np.ndarray


def _validate_depth_grid(depth_map: np.ndarray) -> tuple[int, int]:
    if not isinstance(depth_map, np.ndarray) or depth_map.ndim != 2:
        raise ValueError("Experimental depth map must be a two-dimensional array.")
    height, width = depth_map.shape
    if height <= 0 or width <= 0:
        raise ValueError("Experimental depth map dimensions must be positive.")
    return height, width


def _mask_on_depth_grid(mask: np.ndarray, depth_shape: tuple[int, int]) -> np.ndarray:
    """Align a categorical mask to a depth grid using nearest-neighbour only."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Experimental mask must be a two-dimensional boolean array.")
    if not np.any(mask):
        raise ValueError("Experimental mask is empty.")

    if mask.shape == depth_shape:
        return mask

    target_height, target_width = depth_shape
    resized = cv2.resize(
        mask.astype(np.uint8),
        (target_width, target_height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    if not np.any(resized):
        raise ValueError("Mask became empty after alignment to the depth grid.")
    return resized


def _focal_length_on_depth_grid(item: Item, depth_map: np.ndarray) -> float:
    """Scale dataset calibration from the original RGB grid to a depth grid.

    The production Vision Service returns diagnostic arrays downsampled to a
    maximum side of 512 pixels. MetaFood3D's camera calibration is derived on
    the original RGB image. This helper keeps those coordinate systems aligned
    without ever consuming model-inferred focal values.
    """
    source_focal = item.focal_length_px
    if (
        source_focal is None
        or not np.isfinite(float(source_focal))
        or float(source_focal) <= 0
    ):
        raise ValueError(
            "This experimental volume variant requires an independently calibrated focal length."
        )

    target_height, target_width = _validate_depth_grid(depth_map)

    try:
        with Image.open(item.rgb_path) as source_image:
            source_width, source_height = source_image.size
    except Exception as exc:
        raise ValueError("Unable to read source image dimensions for focal calibration.") from exc

    if source_width <= 0 or source_height <= 0:
        raise ValueError("Source image dimensions must be positive.")

    scale_x = target_width / float(source_width)
    scale_y = target_height / float(source_height)

    # The remote serializer preserves aspect ratio and rounds each target
    # dimension to the nearest pixel. Permit at most a one-pixel rounding
    # difference, but reject a true non-uniform resize.
    expected_target_height = source_height * scale_x
    if abs(expected_target_height - target_height) > 1.0:
        raise ValueError(
            "Depth grid aspect ratio does not match the source image; "
            "camera calibration cannot be transformed safely."
        )

    focal_for_grid = float(source_focal) * scale_x
    if not np.isfinite(focal_for_grid) or focal_for_grid <= 0:
        raise ValueError("Scaled dataset focal calibration is invalid.")
    return focal_for_grid


def _run(
    depth_map: np.ndarray,
    mask: np.ndarray,
    focal_length_px: float,
) -> float:
    """Run the legacy experimental volume estimator on aligned inputs."""
    depth_shape = _validate_depth_grid(depth_map)
    aligned_mask = _mask_on_depth_grid(mask, depth_shape)

    if (
        not np.isfinite(float(focal_length_px))
        or float(focal_length_px) <= 0
    ):
        raise ValueError("Experimental focal calibration must be positive and finite.")

    result = estimate_volume_cm3(
        depth_map=depth_map,
        mask=aligned_mask,
        focal_length_px=float(focal_length_px),
    )
    return float(result["volume_cm3"])


def variant_A(item: Item, pred: Predictions) -> float:
    """A: predicted depth and predicted mask on the prediction grid."""
    focal = _focal_length_on_depth_grid(item, pred.depth_map)
    return _run(pred.depth_map, pred.mask, focal)


def variant_B(item: Item, pred: Predictions) -> float:
    """B: GT depth + predicted mask, aligned to the GT depth grid."""
    if item.gt_depth_map is None:
        raise ValueError("B requires gt_depth_map.")
    focal = _focal_length_on_depth_grid(item, item.gt_depth_map)
    mask = _mask_on_depth_grid(pred.mask, item.gt_depth_map.shape)
    return _run(item.gt_depth_map, mask, focal)


def variant_C(item: Item, pred: Predictions) -> float:
    """C: predicted depth + GT mask, aligned to the prediction grid."""
    if item.gt_mask is None:
        raise ValueError("C requires gt_mask.")
    focal = _focal_length_on_depth_grid(item, pred.depth_map)
    mask = _mask_on_depth_grid(item.gt_mask, pred.depth_map.shape)
    return _run(pred.depth_map, mask, focal)


def variant_D(item: Item, pred: Predictions) -> float:
    """D: GT depth + GT mask."""
    if item.gt_depth_map is None or item.gt_mask is None:
        raise ValueError("D requires gt_depth_map and gt_mask.")
    focal = _focal_length_on_depth_grid(item, item.gt_depth_map)
    return _run(item.gt_depth_map, item.gt_mask, focal)


def variant_E(item: Item, pred: Predictions) -> float:
    """E: GT depth + GT mask with the legacy eight-pixel dilation ring removed."""
    if item.gt_depth_map is None or item.gt_mask is None:
        raise ValueError("E requires gt_depth_map and gt_mask.")
    focal = _focal_length_on_depth_grid(item, item.gt_depth_map)
    depth, mask = _strip_dilation_effect(item.gt_depth_map, item.gt_mask)
    return _run(depth, mask, focal)


def variant_F(item: Item, pred: Predictions) -> float:
    """F: GT depth scaled by 0.9 + GT mask."""
    if item.gt_depth_map is None or item.gt_mask is None:
        raise ValueError("F requires gt_depth_map and gt_mask.")
    focal = _focal_length_on_depth_grid(item, item.gt_depth_map)
    depth = scale_depth(item.gt_depth_map, 0.9)
    return _run(depth, item.gt_mask, focal)


def variant_G(item: Item, pred: Predictions) -> float:
    """G: GT depth scaled by 1.1 + GT mask."""
    if item.gt_depth_map is None or item.gt_mask is None:
        raise ValueError("G requires gt_depth_map and gt_mask.")
    focal = _focal_length_on_depth_grid(item, item.gt_depth_map)
    depth = scale_depth(item.gt_depth_map, 1.1)
    return _run(depth, item.gt_mask, focal)


def variant_H(item: Item, pred: Predictions) -> float:
    """H: GT depth + GT mask eroded by ten pixels."""
    if item.gt_depth_map is None or item.gt_mask is None:
        raise ValueError("H requires gt_depth_map and gt_mask.")
    focal = _focal_length_on_depth_grid(item, item.gt_depth_map)
    mask = erode_mask(item.gt_mask, iterations=10)
    return _run(item.gt_depth_map, mask, focal)


def variant_I(item: Item, pred: Predictions) -> float:
    """I: GT depth + GT mask eroded by twenty pixels."""
    if item.gt_depth_map is None or item.gt_mask is None:
        raise ValueError("I requires gt_depth_map and gt_mask.")
    focal = _focal_length_on_depth_grid(item, item.gt_depth_map)
    mask = erode_mask(item.gt_mask, iterations=20)
    return _run(item.gt_depth_map, mask, focal)


def _strip_dilation_effect(
    depth_map: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove pixels in the eight-pixel dilation ring from plane sampling."""
    from scipy.ndimage import binary_dilation

    ring = binary_dilation(mask, iterations=8)
    depth_out = depth_map.astype(np.float32).copy()
    depth_out[ring & ~mask] = np.nan
    return depth_out, mask


VariantFn = Callable[[Item, Predictions], float]

VARIANTS: dict[str, VariantFn] = {
    "A": variant_A,
    "B": variant_B,
    "C": variant_C,
    "D": variant_D,
    "E": variant_E,
    "F": variant_F,
    "G": variant_G,
    "H": variant_H,
    "I": variant_I,
}
