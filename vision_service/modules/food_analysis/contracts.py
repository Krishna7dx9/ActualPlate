import math

import numpy as np

from vision_service.config import MAX_FOOD_LABEL_LENGTH
from vision_service.modules.food_analysis.types import InferenceResult


def is_positive_finite_number(value: object) -> bool:
    """Accept positive finite numbers, excluding booleans."""
    if not isinstance(value, (int, float, np.number)) or isinstance(
        value, (bool, np.bool_)
    ):
        return False
    try:
        return math.isfinite(float(value)) and float(value) > 0
    except (OverflowError, TypeError, ValueError):
        return False


def validate_inference_result(result: InferenceResult) -> None:
    """Validate internal inference output before application processing."""
    if len(result.foods) != len(result.masks):
        raise ValueError("Inference foods and masks must have matching lengths.")
    if not isinstance(result.depth_map, np.ndarray) or result.depth_map.ndim != 2:
        raise ValueError("Inference depth map must be a two-dimensional array.")

    for food, mask in zip(result.foods, result.masks):
        if (
            not isinstance(food.label, str)
            or not food.label.strip()
            or len(food.label.strip()) > MAX_FOOD_LABEL_LENGTH
        ):
            raise ValueError("Inference returned an invalid food label.")
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != np.bool_
            or mask.shape != result.depth_map.shape
        ):
            raise ValueError("Inference returned an invalid food mask.")
        if not np.any(mask):
            raise ValueError("Inference returned an empty food mask.")
