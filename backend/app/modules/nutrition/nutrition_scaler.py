"""Validate FatSecret nutrition and scale it to a requested food mass."""

import math


NUTRIENT_FIELDS = (
    "calories",
    "protein",
    "fat",
    "carbohydrate",
    "fiber",
    "sugar",
    "sodium",
)


class NutritionScalingError(ValueError):
    """Raised when normalized provider nutrition cannot be safely scaled."""


def _positive_finite_number(value, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NutritionScalingError(f"{field} must be a positive finite number.")

    try:
        valid = math.isfinite(value) and value > 0
    except (OverflowError, TypeError, ValueError):
        valid = False

    if not valid:
        raise NutritionScalingError(f"{field} must be a positive finite number.")
    return float(value)


def _non_negative_finite_number(value, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NutritionScalingError(
            f"{field} must be a non-negative finite number."
        )

    try:
        valid = math.isfinite(value) and value >= 0
    except (OverflowError, TypeError, ValueError):
        valid = False

    if not valid:
        raise NutritionScalingError(
            f"{field} must be a non-negative finite number."
        )
    return float(value)


def scale_nutrition_to_mass(nutrition_data: dict, mass_g: float | None = None) -> dict:
    """Return reference-serving nutrition or scale it to an estimated mass.

    When `mass_g` is omitted, the result describes the provider's normalized
    reference serving and uses its gram weight as the result mass. When supplied,
    `mass_g` is the estimated food mass from image analysis.
    """
    if not isinstance(nutrition_data, dict):
        raise NutritionScalingError("Nutrition provider data must be an object.")

    food_name = nutrition_data.get("food_name")
    food_id = nutrition_data.get("food_id")
    if not isinstance(food_name, str) or not food_name.strip():
        raise NutritionScalingError("Nutrition data is missing a valid food name.")
    if not isinstance(food_id, str) or not food_id.strip():
        raise NutritionScalingError("Nutrition data is missing a valid food identifier.")

    reference = nutrition_data.get("reference_serving")
    if not isinstance(reference, dict):
        raise NutritionScalingError("Reference serving is missing or invalid.")

    description = reference.get("description")
    if not isinstance(description, str) or not description.strip():
        raise NutritionScalingError("Reference serving description is missing or invalid.")
    if reference.get("unit") != "g":
        raise NutritionScalingError("Reference serving weight must be normalized to grams.")

    reference_grams = _positive_finite_number(
        reference.get("grams"),
        field="reference_serving.grams",
    )
    actual_mass_g = (
        reference_grams
        if mass_g is None
        else _positive_finite_number(mass_g, field="mass_g")
    )

    scale_factor = actual_mass_g / reference_grams
    if not math.isfinite(scale_factor) or scale_factor <= 0:
        raise NutritionScalingError("Nutrition scale factor is invalid.")

    scaled_nutrients = {}
    for nutrient in NUTRIENT_FIELDS:
        if nutrient not in reference:
            raise NutritionScalingError(
                f"Reference serving is missing the {nutrient} nutrient."
            )
        reference_value = _non_negative_finite_number(
            reference[nutrient],
            field=f"reference_serving.{nutrient}",
        )
        scaled_value = reference_value * scale_factor
        if not math.isfinite(scaled_value):
            raise NutritionScalingError(
                f"Scaled {nutrient} value is not finite."
            )
        scaled_nutrients[nutrient] = round(scaled_value, 2)

    return {
        "food_name": food_name.strip(),
        "food_id": food_id.strip(),
        "mass_g": round(actual_mass_g, 2),
        "scale_factor": round(scale_factor, 4),
        "reference_serving": {
            "description": description.strip(),
            "grams": reference_grams,
            "unit": "g",
        },
        "nutrition": scaled_nutrients,
    }
