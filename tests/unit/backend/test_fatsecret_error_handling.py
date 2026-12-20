from unittest.mock import patch

from backend.app.modules.food_analysis import service as food_analysis_service
from backend.app.modules.nutrition import service as nutrition_service
from backend.app.modules.nutrition.providers.fatsecret_client import (
    FatSecretRateLimitError,
)


def test_nutrition_service_preserves_safe_provider_error_fields():
    provider_error = FatSecretRateLimitError(
        "RATE_LIMITED",
        "FatSecret rate limit reached. Try again later.",
        http_status=429,
        provider_code="11",
        retryable=True,
    )

    with patch.object(nutrition_service, "search_food", side_effect=provider_error):
        result = nutrition_service.get_food_nutrition("rice")

    assert result == {
        "error": "FatSecret rate limit reached. Try again later.",
        "code": "RATE_LIMITED",
        "provider_http_status": 429,
        "provider_code": "11",
        "retryable": True,
    }


def test_food_analysis_logs_typed_provider_error_and_continues_other_foods():
    detected_foods = [
        {"search_query": "rice", "density_g_cm3": 0.8},
        {"search_query": "beans", "density_g_cm3": 0.9},
    ]
    foods_data = [
        {"label": "rice", "volume_cm3": 100.0, "volume_status": "valid"},
        {"label": "beans", "volume_cm3": 50.0, "volume_status": "valid"},
    ]
    provider_error = FatSecretRateLimitError(
        "RATE_LIMITED",
        "FatSecret rate limit reached. Try again later.",
        http_status=429,
        provider_code="11",
        retryable=True,
    )

    with (
        patch.object(
            food_analysis_service,
            "search_food",
            side_effect=[provider_error, {"food_name": "Beans"}],
        ),
        patch.object(
            food_analysis_service,
            "scale_nutrition_to_mass",
            return_value={"food_name": "Beans", "mass_g": 45.0},
        ),
        patch.object(food_analysis_service.logger, "warning") as mock_warning,
    ):
        result = food_analysis_service.build_nutrition_results(
            detected_foods,
            foods_data,
        )

    assert result == [{"food_name": "Beans", "mass_g": 45.0}]
    mock_warning.assert_called_once()
    assert mock_warning.call_args.kwargs["extra"] == {
        "event": "nutrition_enrichment_failed",
        "provider_error_code": "RATE_LIMITED",
        "provider_http_status": 429,
        "provider_code": "11",
    }
