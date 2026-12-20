import os
from unittest.mock import patch

from fastapi.testclient import TestClient


os.environ["VISION_API_TOKEN"] = "test-token"

from vision_service.main import app


def test_application_registers_health_and_detect_routes():
    paths = {route.path for route in app.routes}
    assert "/health" in paths
    assert "/detect" in paths


def test_health_endpoint_preserves_existing_response_contract():
    with patch(
        "vision_service.modules.health.router.models_loaded",
        return_value=False,
    ):
        response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "ActualPlate Vision API",
        "models_loaded": False,
    }
