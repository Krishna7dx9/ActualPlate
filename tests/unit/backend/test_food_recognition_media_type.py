from unittest.mock import MagicMock, patch

import pytest
from openai import OpenAIError

from backend.app.modules.food_analysis.providers.food_recognition import (
    FoodRecognitionError,
    _validate_items,
    detect_food,
)


def test_detect_food_uses_verified_media_type_in_data_uri():
    response = MagicMock()
    response.choices[0].message.content = "[]"

    with patch(
        "backend.app.modules.food_analysis.providers.food_recognition.client.chat.completions.create",
        return_value=response,
    ) as mock_create:
        result = detect_food(b"original-png-content", media_type="image/png")

    assert result == []
    message_content = mock_create.call_args.kwargs["messages"][0]["content"]
    image_url = message_content[1]["image_url"]["url"]
    assert image_url.startswith("data:image/png;base64,")



def test_validate_items_rejects_missing_or_invalid_physical_estimates():
    items = [
        {
            "search_query": "pizza",
            "density_g_cm3": 0.9,
            "estimated_diameter_cm": 20.0,
        },
        {
            "search_query": "fries",
            "density_g_cm3": 0.5,
            "estimated_diameter_cm": 10.0,
            "estimated_thickness_cm": float("nan"),
        },
        {
            "search_query": "burger",
            "density_g_cm3": 0.8,
            "estimated_diameter_cm": True,
            "estimated_thickness_cm": 3.0,
        },
    ]

    assert _validate_items(items) == []


def test_detect_food_maps_provider_errors_to_safe_exception():
    with (
        patch(
            "backend.app.modules.food_analysis.providers.food_recognition.client.chat.completions.create",
            side_effect=OpenAIError("private provider response"),
        ),
        pytest.raises(FoodRecognitionError, match="temporarily unavailable") as exc_info,
    ):
        detect_food(b"original-image-bytes", media_type="image/jpeg")

    assert "private provider response" not in str(exc_info.value)
