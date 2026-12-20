from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vision_service.modules.food_analysis.inference.types import (
    DepthEstimate,
    InferenceStageError,
)


def _to_numpy(value: Any) -> np.ndarray:
    """Detach model tensors before converting their data to NumPy."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _remove_single_batch_dimension(
    value: np.ndarray,
    *,
    expected_dimensions: int,
    field_name: str,
) -> np.ndarray:
    """Accept MoGe's documented unbatched or single-item batched output."""
    if value.ndim == expected_dimensions + 1 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != expected_dimensions:
        raise InferenceStageError(
            "depth_estimation",
            f"MoGe-2 returned a malformed {field_name} shape.",
        )
    return value


def estimate_depth(
    *,
    image: np.ndarray,
    model: Any,
    device: torch.device,
) -> DepthEstimate:
    """Return MoGe-2 metric depth in source-image coordinates.

    Focal length and camera intrinsics are intentionally not part of the
    production inference contract. The active volume calculation does not
    consume them, and the application has no independently calibrated
    camera parameters for single-image inputs.
    """
    try:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise InferenceStageError("depth_estimation", "Source RGB image is invalid.")

        image_height, image_width = image.shape[:2]
        image_tensor = torch.as_tensor(
            image,
            dtype=torch.float32,
            device=device,
        ).div_(255.0)
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)

        # MoGe-2 masks invalid geometry by replacing depth with +inf when
        # apply_mask=True. Request the raw depth and apply its validity mask
        # explicitly so invalid pixels can be represented as NaN.
        prediction = model.infer(image_tensor, apply_mask=False)
        if not isinstance(prediction, dict) or "depth" not in prediction:
            raise InferenceStageError("depth_estimation", "MoGe-2 returned no depth map.")
        if "mask" not in prediction:
            raise InferenceStageError("depth_estimation", "MoGe-2 returned no validity mask.")

        raw_depth = _remove_single_batch_dimension(
            _to_numpy(prediction["depth"]),
            expected_dimensions=2,
            field_name="depth map",
        )
        raw_mask = _remove_single_batch_dimension(
            _to_numpy(prediction["mask"]),
            expected_dimensions=2,
            field_name="validity mask",
        )

        expected_shape = (image_height, image_width)
        if raw_depth.shape != expected_shape or raw_mask.shape != expected_shape:
            raise InferenceStageError(
                "depth_estimation",
                "MoGe-2 output dimensions do not match the source image.",
            )
        if raw_mask.dtype != np.bool_:
            raise InferenceStageError(
                "depth_estimation",
                "MoGe-2 returned a validity mask with an invalid type.",
            )
        if not np.issubdtype(raw_depth.dtype, np.number):
            raise InferenceStageError(
                "depth_estimation",
                "MoGe-2 returned a depth map with an invalid type.",
            )

        depth_values = np.asarray(raw_depth, dtype=np.float32)
        valid_mask = np.asarray(raw_mask, dtype=bool)
        if not np.any(valid_mask):
            raise InferenceStageError(
                "depth_estimation",
                "MoGe-2 returned no valid depth pixels.",
            )

        valid_depth = depth_values[valid_mask]
        if not np.isfinite(valid_depth).all() or np.any(valid_depth <= 0):
            raise InferenceStageError(
                "depth_estimation",
                "MoGe-2 returned invalid metric depth at pixels marked valid.",
            )

        # Invalid MoGe pixels are explicitly unknown. Do not invent a depth
        # value for them; downstream volume logic already excludes non-finite
        # depth values from its per-food statistics and integration.
        depth_map = np.full(expected_shape, np.nan, dtype=np.float32)
        depth_map[valid_mask] = valid_depth

        return DepthEstimate(depth_map=np.ascontiguousarray(depth_map))
    except InferenceStageError:
        raise
    except Exception as exc:
        raise InferenceStageError(
            "depth_estimation",
            "MoGe-2 depth estimation failed.",
        ) from exc
