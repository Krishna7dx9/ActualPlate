import math


def _is_positive_finite_number(value) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False

    try:
        return math.isfinite(value) and value > 0
    except (OverflowError, TypeError, ValueError):
        return False


def format_nutrition_response(nutrition_data, mass_g=None):
    """
    Scale FatSecret reference nutrition to the actual mass of the food.

    Requires a positive finite reference serving size and a positive finite
    estimated food mass. Invalid inputs return an error object.
    """
    if not isinstance(nutrition_data, dict):
        return {"error": "nutrition data missing or invalid"}

    reference = nutrition_data.get("reference_serving")
    if not isinstance(reference, dict):
        return {
            "error": "reference_serving missing or invalid",
            "food_name": nutrition_data.get("food_name"),
            "food_id": nutrition_data.get("food_id"),
        }

    reference_grams = reference.get("grams")
    if not _is_positive_finite_number(reference_grams):
        return {
            "error": "reference_serving.grams missing or invalid",
            "food_name": nutrition_data.get("food_name"),
            "food_id": nutrition_data.get("food_id"),
            "reference_serving": {
                "description": reference.get("description"),
                "grams": reference_grams,
                "unit": reference.get("unit"),
            },
        }

    if not _is_positive_finite_number(mass_g):
        return {
            "error": "mass_g missing or invalid",
            "food_name": nutrition_data.get("food_name"),
            "food_id": nutrition_data.get("food_id"),
            "mass_g": mass_g,
        }

    scale = float(mass_g) / float(reference_grams)
    if not math.isfinite(scale) or scale <= 0:
        return {
            "error": "nutrition scale factor is invalid",
            "food_name": nutrition_data.get("food_name"),
            "food_id": nutrition_data.get("food_id"),
            "mass_g": mass_g,
        }

    def scaled(key):
        value = reference.get(key, 0) or 0
        return round(value * scale, 2)

    return {
        "food_name": nutrition_data["food_name"],
        "food_id": nutrition_data["food_id"],
        "mass_g": round(mass_g, 2),
        "scale_factor": round(scale, 4),
        "reference_serving": {
            "description": reference.get("description"),
            "grams": reference_grams,
            "unit": reference.get("unit"),
        },
        "nutrition": {
            "calories": scaled("calories"),
            "protein": scaled("protein"),
            "fat": scaled("fat"),
            "carbohydrate": scaled("carbohydrate"),
            "fiber": scaled("fiber"),
            "sugar": scaled("sugar"),
            "sodium": scaled("sodium"),
        },
    }
