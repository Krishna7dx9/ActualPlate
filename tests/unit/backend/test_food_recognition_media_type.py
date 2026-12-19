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



def test_validate_items_preserves_food_without_fabricated_scale_estimates():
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
        {
            "search_query": "invalid-density",
            "density_g_cm3": 10 ** 1000,
            "estimated_diameter_cm": 10.0,
            "estimated_thickness_cm": 2.0,
        },
    ]

    result = _validate_items(items)

    assert [item["search_query"] for item in result] == [
        "pizza",
        "fries",
        "burger",
    ]
    assert result[0]["estimated_diameter_cm"] == 20.0
    assert result[0]["estimated_thickness_cm"] is None
    assert result[1]["estimated_thickness_cm"] is None
    assert result[2]["estimated_diameter_cm"] is None
    assert all(item["density_g_cm3"] > 0 for item in result)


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


@pytest.mark.parametrize(
    "label",
    [
        "",
        "   ",
        "pizza,fries",
        "pizza\nfries",
        "x" * 101,
    ],
)
def test_validate_items_rejects_invalid_food_labels(label):
    assert _validate_items(
        [
            {
                "search_query": label,
                "density_g_cm3": 0.9,
                "estimated_diameter_cm": 10.0,
                "estimated_thickness_cm": 2.0,
            }
        ]
    ) == []


@pytest.mark.parametrize("density", [0, -1, True, float("nan"), float("inf")])
def test_validate_items_rejects_invalid_density(density):
    assert _validate_items(
        [
            {
                "search_query": "pizza",
                "density_g_cm3": density,
                "estimated_diameter_cm": 10.0,
                "estimated_thickness_cm": 2.0,
            }
        ]
    ) == []


def test_validate_items_preserves_valid_gemma_scale_estimates():
    result = _validate_items(
        [
            {
                "search_query": "  bagel  ",
                "density_g_cm3": 0.8,
                "estimated_diameter_cm": 11.5,
                "estimated_thickness_cm": 3.2,
            }
        ]
    )

    assert result == [
        {
            "search_query": "bagel",
            "density_g_cm3": 0.8,
            "estimated_diameter_cm": 11.5,
            "estimated_thickness_cm": 3.2,
        }
    ]
