"""Validate and aggregate per-food nutrition values into meal totals."""

import math


NUTRIENT_FIELDS = (
    "calories",
    "protein",
    "fat",
    "carbohydrate",
    "sugar",
    "fiber",
    "sodium",
)


def _validated_nutrient(value, *, field: str, food_index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Food at index {food_index} has an invalid {field} nutrient."
        )

    try:
        valid = math.isfinite(value) and value >= 0
    except (OverflowError, TypeError, ValueError):
        valid = False

    if not valid:
        raise ValueError(
            f"Food at index {food_index} has an invalid {field} nutrient."
        )
    return float(value)


def aggregate_nutrition(nutrition_results):
    """Sum validated nutrient values; missing optional fields contribute zero."""
    if not isinstance(nutrition_results, list):
        raise ValueError("Nutrition results must be a list.")

    values_by_nutrient = {field: [] for field in NUTRIENT_FIELDS}

    for index, food in enumerate(nutrition_results):
        if not isinstance(food, dict):
            raise ValueError(f"Nutrition result at index {index} must be an object.")

        nutrition = food.get("nutrition")
        if not isinstance(nutrition, dict):
            raise ValueError(
                f"Nutrition result at index {index} must contain a nutrition object."
            )

        for field in NUTRIENT_FIELDS:
            if field not in nutrition:
                raise ValueError(
                    f"Food at index {index} is missing the required {field} nutrient."
                )
            value = _validated_nutrient(
                nutrition[field],
                field=field,
                food_index=index,
            )
            values_by_nutrient[field].append(value)

    totals = {}
    for field, values in values_by_nutrient.items():
        try:
            total = math.fsum(values)
        except OverflowError as exc:
            raise ValueError(f"Aggregated {field} total is not finite.") from exc
        if not math.isfinite(total):
            raise ValueError(f"Aggregated {field} total is not finite.")
        totals[field] = round(total, 2)

    return totals
