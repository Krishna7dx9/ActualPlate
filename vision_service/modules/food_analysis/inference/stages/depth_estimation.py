from __future__ import annotations

import math
from typing import Any

import cv2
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


def _extract_focal_length(prediction: dict, focal_px_override: float | None) -> float:
    intrinsics = prediction.get("intrinsics")
    if intrinsics is not None:
        matrix = _to_numpy(intrinsics)
        if matrix.shape == (1, 3, 3):
            focal_length = float(matrix[0, 0, 0])
        elif matrix.shape == (3, 3):
            focal_length = float(matrix[0, 0])
        else:
            raise InferenceStageError("depth_estimation", "MoGe-2 returned malformed camera intrinsics.")
    elif focal_px_override is not None:
        focal_length = float(focal_px_override)
    else:
        # Preserve the established API fallback for models that omit intrinsics.
        focal_length = 1000.0

    if not math.isfinite(focal_length) or focal_length <= 0:
        raise InferenceStageError("depth_estimation", "MoGe-2 returned an invalid focal length.")
    return focal_length


def estimate_depth(
    *,
    image: np.ndarray,
    model: Any,
    device: torch.device,
    focal_px_override: float | None = None,
) -> DepthEstimate:
    """Run MoGe-2 and return a validated metric depth map in source-image space."""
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

        prediction = model.infer(image_tensor)
        if not isinstance(prediction, dict) or "depth" not in prediction:
            raise InferenceStageError("depth_estimation", "MoGe-2 returned no depth map.")

        depth_map = _to_numpy(prediction["depth"])
        while depth_map.ndim > 2 and depth_map.shape[0] == 1:
            depth_map = depth_map[0]
        if depth_map.ndim != 2 or not np.issubdtype(depth_map.dtype, np.number):
            raise InferenceStageError("depth_estimation", "MoGe-2 returned a malformed depth map.")

        depth_map = np.asarray(depth_map, dtype=np.float32)
        if not np.isfinite(depth_map).all() or np.any(depth_map <= 0):
            raise InferenceStageError("depth_estimation", "MoGe-2 returned non-positive or non-finite depth values.")

        if depth_map.shape != (image_height, image_width):
            depth_map = cv2.resize(
                depth_map,
                (image_width, image_height),
                interpolation=cv2.INTER_LINEAR,
            ).astype(np.float32)

        if (
            depth_map.shape != (image_height, image_width)
            or not np.isfinite(depth_map).all()
            or np.any(depth_map <= 0)
        ):
            raise InferenceStageError("depth_estimation", "Resized depth map failed validation.")

        focal_length_px = _extract_focal_length(prediction, focal_px_override)
        return DepthEstimate(
            depth_map=np.ascontiguousarray(depth_map),
            focal_length_px=focal_length_px,
        )
    except InferenceStageError:
        raise
    except Exception as exc:
        raise InferenceStageError("depth_estimation", "MoGe-2 depth estimation failed.") from exc
