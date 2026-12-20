import logging
import os
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import torch


os.environ["VISION_API_TOKEN"] = "test-token"

from vision_service.main import app
from vision_service.modules.food_analysis.inference.models import (
    ModelInitializationError,
)


client = TestClient(app)


def test_application_registers_health_and_detect_routes():
    paths = set(app.openapi()["paths"])

    assert "/health" in paths
    assert "/health/live" in paths
    assert "/health/ready" in paths
    assert "/detect" in paths


def test_health_endpoint_preserves_existing_response_contract():
    with patch(
        "vision_service.modules.health.router.models_loaded",
        return_value=False,
    ):
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "ActualPlate Vision API",
        "models_loaded": False,
    }


def test_liveness_does_not_depend_on_model_initialization():
    with patch(
        "vision_service.modules.health.router.ensure_models_loaded",
        side_effect=AssertionError("liveness must not initialize models"),
    ):
        response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {
        "status": "alive",
        "service": "ActualPlate Vision API",
    }


def test_readiness_returns_service_unavailable_when_initialization_fails():
    with patch(
        "vision_service.modules.health.router.ensure_models_loaded",
        side_effect=ModelInitializationError("test failure"),
    ):
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "Vision Service is not ready."}


def test_readiness_transitions_from_unavailable_to_ready():
    bundle = SimpleNamespace(device=torch.device("cpu"))
    with patch(
        "vision_service.modules.health.router.ensure_models_loaded",
        side_effect=[ModelInitializationError("temporary failure"), bundle],
    ) as initialize:
        unavailable = client.get("/health/ready")
        live = client.get("/health/live")
        ready = client.get("/health/ready")

    assert unavailable.status_code == 503
    assert live.status_code == 200
    assert ready.status_code == 200
    assert ready.json() == {
        "status": "ready",
        "service": "ActualPlate Vision API",
        "models_loaded": True,
        "device": "cpu",
        "models": {
            "grounding_dino": True,
            "sam2": True,
            "moge": True,
        },
    }
    assert initialize.call_count == 2


def test_detect_returns_service_unavailable_when_model_initialization_fails(
    valid_image_bytes,
):
    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        side_effect=ModelInitializationError("test initialization failure"),
    ):
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", valid_image_bytes, "image/jpeg")},
            data={"labels": "rice"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "Vision models are not ready."}


def test_detect_authentication_is_independent_of_model_initialization(
    valid_image_bytes,
    caplog,
):
    supplied_token = "do-not-log-this-sensitive-token"
    caplog.set_level(logging.DEBUG)

    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
    ) as analyze_food_image:
        missing = client.post(
            "/detect",
            files={"file": ("test.jpg", valid_image_bytes, "image/jpeg")},
            data={"labels": "rice"},
        )
        invalid = client.post(
            "/detect",
            files={"file": ("test.jpg", valid_image_bytes, "image/jpeg")},
            data={"labels": "rice"},
            headers={"x-api-token": supplied_token},
        )

    assert missing.status_code == 401
    assert missing.json() == {"detail": "Missing API token."}
    assert invalid.status_code == 401
    assert invalid.json() == {"detail": "Invalid API token."}
    analyze_food_image.assert_not_called()
    assert supplied_token not in missing.text
    assert supplied_token not in invalid.text
    assert supplied_token not in caplog.text
    assert "test-token" not in missing.text
    assert "test-token" not in invalid.text
    assert "test-token" not in caplog.text
