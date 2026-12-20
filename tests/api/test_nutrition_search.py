from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.modules.nutrition.providers.fatsecret_client import (
    FatSecretRateLimitError,
)


def normalized_food():
    return {
        "food_name": "Brown Rice",
        "food_id": "123",
        "reference_serving": {
            "description": "100 g",
            "grams": 100.0,
            "unit": "g",
            "calories": 112.0,
            "protein": 2.6,
            "fat": 0.9,
            "carbohydrate": 23.0,
            "fiber": 1.8,
            "sugar": 0.4,
            "sodium": 5.0,
        },
    }


def test_nutrition_search_returns_reference_serving_and_normalizes_query():
    client = TestClient(create_app(cors_origins=[]))

    with patch(
        "backend.app.modules.nutrition.service.search_food",
        return_value=normalized_food(),
    ) as mock_search:
        response = client.get(
            "/nutrition/search",
            params={"food": "  Brown   Rice  "},
        )

    assert response.status_code == 200
    assert response.json()["mass_g"] == 100.0
    assert response.json()["scale_factor"] == 1.0
    assert response.json()["nutrition"]["calories"] == 112.0
    mock_search.assert_called_once_with("Brown Rice")


def test_legacy_nutrition_route_is_removed():
    client = TestClient(create_app(cors_origins=[]))

    response = client.get("/nutrition", params={"food": "rice"})

    assert response.status_code == 404


def test_nutrition_search_rejects_blank_food_name():
    client = TestClient(create_app(cors_origins=[]))

    response = client.get("/nutrition/search", params={"food": "   "})

    assert response.status_code == 422


def test_nutrition_search_rejects_food_name_over_limit():
    client = TestClient(create_app(cors_origins=[]))

    response = client.get("/nutrition/search", params={"food": "a" * 121})

    assert response.status_code == 422


def test_nutrition_search_rejects_control_characters():
    client = TestClient(create_app(cors_origins=[]))

    response = client.get("/nutrition/search", params={"food": "rice\\x00"})

    assert response.status_code == 422


def test_nutrition_search_maps_provider_rate_limit_to_controlled_http_error():
    client = TestClient(create_app(cors_origins=[]))
    provider_error = FatSecretRateLimitError(
        "RATE_LIMITED",
        "FatSecret rate limit reached. Try again later.",
        http_status=429,
        provider_code="11",
        retryable=True,
    )

    with patch(
        "backend.app.modules.nutrition.service.search_food",
        side_effect=provider_error,
    ):
        response = client.get("/nutrition/search", params={"food": "rice"})

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "RATE_LIMITED"
    assert "private" not in response.text
