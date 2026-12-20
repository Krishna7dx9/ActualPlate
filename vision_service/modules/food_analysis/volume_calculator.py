import math

import numpy as np

from vision_service.modules.food_analysis.contracts import is_positive_finite_number


def calculate_food_volume(
    *,
    depth_map: np.ndarray,
    mask: np.ndarray,
    bbox: object,
    thickness_cm: float,
    diameter_cm: float,
) -> dict:
    """Calculate the active diameter/thickness-scaled volume for one food mask.

    This function preserves the existing production calculation. It does not
    perform supporting-plane fitting or infer missing physical measurements.
    """
    if not is_positive_finite_number(thickness_cm) or not is_positive_finite_number(diameter_cm):
        raise ValueError("Food thickness and diameter must be positive finite numbers.")

    if not isinstance(depth_map, np.ndarray) or depth_map.ndim != 2:
        raise ValueError("Depth map must be a two-dimensional NumPy array.")
    if (
        not isinstance(mask, np.ndarray)
        or mask.dtype != np.bool_
        or mask.shape != depth_map.shape
    ):
        raise ValueError("Food mask must be boolean and match the depth-map dimensions.")

    bbox_is_valid = (
        isinstance(bbox, (list, tuple, np.ndarray))
        and len(bbox) == 4
        and all(
            isinstance(value, (int, float, np.number))
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value))
            and float(value) >= 0
            for value in bbox
        )
        and float(bbox[2]) > float(bbox[0])
        and float(bbox[3]) > float(bbox[1])
    )

    valid_food_mask = mask & np.isfinite(depth_map) & (depth_map > 0)
    if not bbox_is_valid:
        return {
            "volume_cm3": None,
            "volume_status": "unreliable",
            "volume_error": "Insufficient finite depth or invalid bounding box",
        }
    if not np.all(valid_food_mask[mask]):
        return {
            "volume_cm3": None,
            "volume_status": "unreliable",
            "volume_error": "Depth map contains invalid pixels within the food mask",
        }

    finite_food_depth = depth_map[valid_food_mask]
    if finite_food_depth.size == 0:
        return {
            "volume_cm3": None,
            "volume_status": "unreliable",
            "volume_error": "No valid depth pixels overlap the food mask",
        }

    min_depth = float(np.min(finite_food_depth))
    max_depth = float(np.max(finite_food_depth))
    if max_depth > min_depth:
        normalized = (max_depth - depth_map) / (max_depth - min_depth)
        normalized = np.clip(normalized, 0, 1)
        normalized = np.where(np.isfinite(normalized), normalized, 0.0)
    else:
        normalized = np.zeros_like(depth_map)

    real_height = normalized * float(thickness_cm)
    bbox_width_px = float(bbox[2]) - float(bbox[0])
    cm_per_px = float(diameter_cm) / bbox_width_px
    pixel_area_cm2 = cm_per_px ** 2
    volume_cm3 = float(np.sum(real_height[valid_food_mask]) * pixel_area_cm2)

    if (
        is_positive_finite_number(volume_cm3)
        and is_positive_finite_number(cm_per_px)
    ):
        return {
            "volume_cm3": volume_cm3,
            "volume_status": "valid",
            "scale_factor_applied": cm_per_px,
        }

    return {
        "volume_cm3": None,
        "volume_status": "unreliable",
        "volume_error": "Calculated volume is not positive and finite",
    }
