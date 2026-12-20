from backend.app.modules.nutrition.providers.fatsecret_client import (
    FatSecretError,
    search_food,
)
from backend.app.modules.nutrition.formatter import (
    format_nutrition_response,
)


def get_food_nutrition(food_name: str) -> dict:
    """Retrieve and format nutrition information for a food.

    Provider failures are returned as safe structured errors so the existing
    endpoint response contract is preserved without exposing provider bodies.
    """
    try:
        nutrition_data = search_food(food_name)
    except FatSecretError as exc:
        return exc.to_response()

    # Retain compatibility with callers or test doubles using the legacy shape.
    if isinstance(nutrition_data, dict) and "error" in nutrition_data:
        return nutrition_data

    return format_nutrition_response(nutrition_data)
