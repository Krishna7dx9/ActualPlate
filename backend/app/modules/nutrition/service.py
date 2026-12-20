"""Application service for standalone nutrition searches."""

import logging
import unicodedata

from backend.app.modules.nutrition.providers.fatsecret_client import (
    FatSecretError,
    search_food,
)
from backend.app.modules.nutrition.nutrition_scaler import (
    NutritionScalingError,
    scale_nutrition_to_mass,
)


logger = logging.getLogger(__name__)
MAX_FOOD_NAME_LENGTH = 120


class InvalidFoodNameError(ValueError):
    """Raised when a user-supplied food search term is invalid."""


def normalize_food_name(food_name: str) -> str:
    """Normalize whitespace and Unicode while validating a user search term."""
    if not isinstance(food_name, str):
        raise InvalidFoodNameError("Food name must be a string.")

    normalized = unicodedata.normalize("NFKC", food_name)
    normalized = " ".join(normalized.split())
    if not normalized:
        raise InvalidFoodNameError("Food name must not be empty.")
    if len(normalized) > MAX_FOOD_NAME_LENGTH:
        raise InvalidFoodNameError(
            f"Food name must not exceed {MAX_FOOD_NAME_LENGTH} characters."
        )
    if any(unicodedata.category(char) == "Cc" for char in normalized):
        raise InvalidFoodNameError("Food name contains unsupported control characters.")

    return normalized


def get_food_nutrition(food_name: str) -> dict:
    """Search FatSecret and return nutrition for its normalized reference serving.

    Provider and payload failures are converted into safe structured errors.
    The route maps those stable codes to controlled HTTP status responses.
    """
    normalized_name = normalize_food_name(food_name)

    try:
        nutrition_data = search_food(normalized_name)
    except FatSecretError as exc:
        logger.warning(
            "FatSecret nutrition search failed",
            extra={
                "event": "nutrition_search_provider_failed",
                "provider_error_code": exc.code,
                "provider_http_status": exc.http_status,
                "provider_code": exc.provider_code,
            },
        )
        return exc.to_response()

    if not isinstance(nutrition_data, dict) or "error" in nutrition_data:
        logger.warning(
            "FatSecret nutrition search returned an invalid application payload",
            extra={"event": "nutrition_search_payload_invalid"},
        )
        return {
            "error": "Nutrition provider returned an invalid response.",
            "code": "INVALID_PROVIDER_RESPONSE",
        }

    try:
        return scale_nutrition_to_mass(nutrition_data)
    except NutritionScalingError:
        logger.warning(
            "FatSecret nutrition data failed application validation",
            extra={"event": "nutrition_search_data_invalid"},
        )
        return {
            "error": "Nutrition provider returned invalid nutrition data.",
            "code": "INVALID_NUTRITION_DATA",
        }
