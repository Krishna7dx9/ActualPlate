"""Validate and calculate the selected diameter/thickness depth-based volume."""

from __future__ import annotations

import math

import numpy as np

from vision_service.modules.food_analysis.contracts import is_positive_finite_number


def _unreliable(error: str) -> dict:
    """Return the public failure shape used by the Vision Service contract."""
    return {
        "volume_cm3": None,
        "volume_status": "unreliable",
        "volume_error": error,
    }


def _valid_bbox(bbox: object, image_shape: tuple[int, int]) -> bool:
    """Check an xyxy bounding box against the source depth-map coordinates."""
    if not isinstance(bbox, (list, tuple, np.ndarray)):
        return False
    if len(bbox) != 4:
        return False

    values = []
    for value in bbox:
        if not isinstance(value, (int, float, np.number)) or isinstance(
            value, (bool, np.bool_)
        ):
            return False
        try:
            numeric = float(value)
        except (OverflowError, TypeError, ValueError):
            return False
        if not math.isfinite(numeric):
            return False
        values.append(numeric)

    x1, y1, x2, y2 = values
    height, width = image_shape
    return (
        0.0 <= x1 < x2 <= float(width)
        and 0.0 <= y1 < y2 <= float(height)
    )


def _bbox_overlaps_mask(bbox: object, mask: np.ndarray) -> bool:
    """Require the image-space box to cover at least one food-mask pixel."""
    x1, y1, x2, y2 = (float(value) for value in bbox)
    height, width = mask.shape
    left = max(0, int(math.floor(x1)))
    top = max(0, int(math.floor(y1)))
    right = min(width, int(math.ceil(x2)))
    bottom = min(height, int(math.ceil(y2)))
    return right > left and bottom > top and bool(np.any(mask[top:bottom, left:right]))


def calculate_food_volume(
    *,
    depth_map: np.ndarray,
    mask: np.ndarray,
    bbox: object,
    thickness_cm: float,
    diameter_cm: float,
) -> dict:
    """Calculate the selected production volume from depth, mask and physical scale.

    The numerical formula is intentionally unchanged:
    normalize depth within the food mask, scale normalized height by the
    supplied thickness, convert pixel area with diameter / bbox width, then
    sum height times pixel area. This function does not estimate missing
    physical measurements, fit a support plane, or use camera intrinsics.
    """
    if not is_positive_finite_number(thickness_cm):
        raise ValueError("Food thickness must be a positive finite number.")
    if not is_positive_finite_number(diameter_cm):
        raise ValueError("Food diameter must be a positive finite number.")

    if (
        not isinstance(depth_map, np.ndarray)
        or depth_map.ndim != 2
        or depth_map.shape[0] <= 0
        or depth_map.shape[1] <= 0
        or depth_map.dtype.kind not in "fiu"
    ):
        raise ValueError("Depth map must be a non-empty two-dimensional real numeric array.")

    if (
        not isinstance(mask, np.ndarray)
        or mask.dtype != np.bool_
        or mask.ndim != 2
        or mask.shape != depth_map.shape
    ):
        raise ValueError("Food mask must be boolean and match the depth-map dimensions.")

    if not np.any(mask):
        return _unreliable("Food mask is empty.")
    if np.count_nonzero(mask) < 2:
        return _unreliable("Food mask contains insufficient pixels for volume estimation.")

    if not _valid_bbox(bbox, depth_map.shape):
        return _unreliable("Bounding box is invalid or outside the source image.")
    if not _bbox_overlaps_mask(bbox, mask):
        return _unreliable("Bounding box does not overlap the food mask.")

    # NaN is the depth-stage representation for unknown geometry and is
    # allowed only outside the food mask. Infinite and non-positive finite
    # depths violate the metric-depth contract regardless of mask position.
    if np.isinf(depth_map).any():
        return _unreliable("Depth map contains infinite values.")
    finite_depth = depth_map[np.isfinite(depth_map)]
    if finite_depth.size and np.any(finite_depth <= 0):
        return _unreliable("Depth map contains non-positive values.")

    valid_food_mask = mask & np.isfinite(depth_map)
    if not np.all(valid_food_mask[mask]):
        return _unreliable("Depth map contains invalid pixels within the food mask.")

    finite_food_depth = depth_map[valid_food_mask]
    if finite_food_depth.size < 2:
        return _unreliable("Food mask contains insufficient valid depth pixels.")

    min_depth = float(np.min(finite_food_depth))
    max_depth = float(np.max(finite_food_depth))
    if max_depth <= min_depth:
        return _unreliable("Depth variation is insufficient to estimate food height.")

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            # Keep the existing production normalization and integration.
            normalized = (max_depth - depth_map) / (max_depth - min_depth)
            normalized = np.clip(normalized, 0, 1)
            normalized = np.where(np.isfinite(normalized), normalized, 0.0)

            real_height = normalized * float(thickness_cm)
            bbox_width_px = float(bbox[2]) - float(bbox[0])
            cm_per_px = float(diameter_cm) / bbox_width_px
            pixel_area_cm2 = cm_per_px ** 2
            volume_cm3 = float(
                np.sum(real_height[valid_food_mask]) * pixel_area_cm2
            )
    except (FloatingPointError, OverflowError, ZeroDivisionError):
        return _unreliable("Volume calculation overflowed or produced invalid arithmetic.")

    if not is_positive_finite_number(cm_per_px):
        return _unreliable("Calculated pixel scale is not positive and finite.")
    if not is_positive_finite_number(pixel_area_cm2):
        return _unreliable("Calculated pixel area is not positive and finite.")
    if not is_positive_finite_number(volume_cm3):
        return _unreliable("Calculated volume is not positive and finite.")

    return {
        "volume_cm3": volume_cm3,
        "volume_status": "valid",
        "scale_factor_applied": cm_per_px,
    }
