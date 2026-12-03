from backend.app.modules.nutrition.providers.fatsecret_client import search_food
from backend.app.modules.nutrition.formatter import (
    format_nutrition_response,
)


def get_food_nutrition(food_name: str) -> dict:
    """Retrieve and format nutrition information for a food."""

    nutrition_data = search_food(food_name)

    if "error" in nutrition_data:
        return nutrition_data

    return format_nutrition_response(nutrition_data)
