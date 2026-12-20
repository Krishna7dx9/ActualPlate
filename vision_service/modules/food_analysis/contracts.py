import math

import numpy as np

from vision_service.config import MAX_FOOD_LABEL_LENGTH
from vision_service.modules.food_analysis.types import InferenceResult


def is_finite_number(value: object) -> bool:
    """Accept finite numeric values while excluding booleans."""
    if not isinstance(value, (int, float, np.number)) or isinstance(
        value, (bool, np.bool_)
    ):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def is_positive_finite_number(value: object) -> bool:
    """Accept positive finite numbers, excluding booleans."""
    return is_finite_number(value) and float(value) > 0


def validate_inference_result(result: InferenceResult) -> None:
    """Validate pipeline output before the application service consumes it."""
    if len(result.foods) != len(result.masks):
        raise ValueError("Inference foods and masks must have matching lengths.")

    if result.image_width <= 0 or result.image_height <= 0:
        raise ValueError("Inference image dimensions must be positive.")

    if result.depth_map is None:
        if result.foods or result.masks:
            raise ValueError("Depth may be omitted only for an empty detection result.")
        if result.focal_length_px is not None and not is_positive_finite_number(
            result.focal_length_px
        ):
            raise ValueError("Inference focal length must be positive and finite.")
        return

    if (
        not isinstance(result.depth_map, np.ndarray)
        or result.depth_map.ndim != 2
        or result.depth_map.shape != (result.image_height, result.image_width)
        or not np.issubdtype(result.depth_map.dtype, np.number)
    ):
        raise ValueError("Inference depth map has an invalid shape or type.")

    if not np.isfinite(result.depth_map).all() or np.any(result.depth_map <= 0):
        raise ValueError("Inference depth map must contain only positive finite values.")

    if not is_positive_finite_number(result.focal_length_px):
        raise ValueError("Inference focal length must be positive and finite.")

    for food, mask in zip(result.foods, result.masks):
        if (
            not isinstance(food.label, str)
            or not food.label.strip()
            or len(food.label.strip()) > MAX_FOOD_LABEL_LENGTH
        ):
            raise ValueError("Inference returned an invalid food label.")
        if (
            not is_finite_number(food.score)
            or not 0.0 <= float(food.score) <= 1.0
        ):
            raise ValueError("Inference returned an invalid detection score.")
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != np.bool_
            or mask.shape != result.depth_map.shape
        ):
            raise ValueError("Inference returned an invalid food mask.")
        if not np.any(mask):
            raise ValueError("Inference returned an empty food mask.")
        if food.mask_pixels != int(np.count_nonzero(mask)):
            raise ValueError("Inference mask pixel count does not match its mask.")
