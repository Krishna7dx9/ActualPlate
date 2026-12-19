from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.app.integrations.vision_service_client import VisionServiceError
from backend.app.main import app
from backend.app.modules.food_analysis.providers.food_recognition import (
    FoodRecognitionError,
)


client = TestClient(app)


@pytest.mark.parametrize(
    ("service_error", "expected_detail"),
    [
        (
            FoodRecognitionError("private provider details"),
            "Food recognition service is temporarily unavailable.",
        ),
        (
            VisionServiceError("private worker details"),
            "Vision analysis service is temporarily unavailable.",
        ),
    ],
)
def test_external_service_failures_return_safe_responses(
    valid_image_bytes,
    service_error,
    expected_detail,
):
    with patch(
        "backend.app.modules.food_analysis.router.service.process_image",
        new_callable=AsyncMock,
        side_effect=service_error,
    ):
        response = client.post(
            "/upload-image",
            files={"file": ("meal.jpg", valid_image_bytes, "image/jpeg")},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": expected_detail}
    assert "private" not in response.text
