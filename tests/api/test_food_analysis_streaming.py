import base64
import json
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import create_app


TEST_ALLOWED_ORIGIN = "https://frontend.example"
client = TestClient(create_app(cors_origins=[TEST_ALLOWED_ORIGIN]))


def parse_sse_events(response_text):
    return [
        json.loads(line.removeprefix("data: "))
        for line in response_text.splitlines()
        if line.startswith("data: ")
    ]


def test_stream_upload_emits_expected_events_and_strips_masks(valid_image_bytes):
    detected_foods = [{
        "search_query": "pizza",
        "density_g_cm3": 0.9,
        "estimated_thickness_cm": 2.0,
        "estimated_diameter_cm": 20.0,
    }]

    foods_data = [{
        "label": "pizza",
        "volume_cm3": 150.0,
        "bbox": [0, 0, 7, 7],
        "mask_b64": base64.b64encode(b"fake-mask").decode("utf-8"),
    }]

    image_array = np.zeros((8, 8, 3), dtype=np.uint8)
    mask_array = np.zeros((8, 8), dtype=np.uint8)
    encoded_preview = np.frombuffer(b"fake-preview", dtype=np.uint8)

    with (
        patch("backend.app.modules.food_analysis.service.recognize_foods", return_value=detected_foods),
        patch("backend.app.modules.food_analysis.service.detect_geometry", return_value={"foods": foods_data, "depth_b64": "fake-depth"}),
        patch("backend.app.modules.food_analysis.service.build_nutrition_results", return_value=[]),
        patch("backend.app.modules.food_analysis.service.aggregate_nutrition", return_value={}),
        patch(
            "backend.app.modules.food_analysis.streaming.cv2.imdecode",
            side_effect=[image_array, mask_array],
        ),
        patch("backend.app.modules.food_analysis.streaming.cv2.imencode", return_value=(True, encoded_preview)),
    ):
        response = client.post(
            "/upload-image-stream",
            files={"file": ("pizza.jpg", valid_image_bytes, "image/jpeg")},
            headers={"Origin": TEST_ALLOWED_ORIGIN},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["access-control-allow-origin"] == TEST_ALLOWED_ORIGIN

    events = parse_sse_events(response.text)

    assert [event["step"] for event in events] == [
        "gemma", "gemma", "dino", "dino", "sam2",
        "depth", "volume", "nutrition", "nutrition",
    ]

    final_event = events[-1]
    final_payload = final_event["final"]

    assert final_event["status"] == "done"
    assert final_payload["total_detected"] == 1
    assert final_payload["vlm_output"] == detected_foods
    assert "mask_b64" not in final_payload["geometry"][0]


def test_stream_upload_stops_when_no_food_is_detected(valid_image_bytes):
    with (
        patch("backend.app.modules.food_analysis.service.recognize_foods", return_value=[]),
        patch("backend.app.modules.food_analysis.service.detect_geometry") as mock_geometry,
    ):
        response = client.post(
            "/upload-image-stream",
            files={"file": ("empty.jpg", valid_image_bytes, "image/jpeg")},
        )

    assert response.status_code == 200

    events = parse_sse_events(response.text)

    assert len(events) == 2
    assert [event["status"] for event in events] == ["running", "done"]
    assert all(event["step"] == "gemma" for event in events)
    mock_geometry.assert_not_called()



def test_stream_upload_reports_safe_food_recognition_failure(valid_image_bytes):
    from backend.app.modules.food_analysis.providers.food_recognition import (
        FoodRecognitionError,
    )

    with patch(
        "backend.app.modules.food_analysis.service.recognize_foods",
        side_effect=FoodRecognitionError("private provider details"),
    ):
        response = client.post(
            "/upload-image-stream",
            files={"file": ("meal.jpg", valid_image_bytes, "image/jpeg")},
        )

    events = parse_sse_events(response.text)
    assert response.status_code == 200
    assert events[-1]["step"] == "gemma"
    assert events[-1]["status"] == "error"
    assert "temporarily unavailable" in events[-1]["message"]
    assert "private provider details" not in response.text


def test_stream_upload_reports_safe_vision_service_failure(valid_image_bytes):
    from backend.app.integrations.vision_service_client import VisionServiceError

    detected_foods = [{"search_query": "pizza"}]
    with (
        patch(
            "backend.app.modules.food_analysis.service.recognize_foods",
            return_value=detected_foods,
        ),
        patch(
            "backend.app.modules.food_analysis.service.detect_geometry",
            side_effect=VisionServiceError("private endpoint details"),
        ),
    ):
        response = client.post(
            "/upload-image-stream",
            files={"file": ("meal.jpg", valid_image_bytes, "image/jpeg")},
        )

    events = parse_sse_events(response.text)
    assert response.status_code == 200
    assert events[-1]["step"] == "dino"
    assert events[-1]["status"] == "error"
    assert "temporarily unavailable" in events[-1]["message"]
    assert "private endpoint details" not in response.text
