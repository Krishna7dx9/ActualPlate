import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import io
import json
import os
import threading
import numpy as np
from PIL import Image

# Set the token before importing the app to pass startup validation
os.environ["VISION_API_TOKEN"] = "test-token"

from vision_service.main import app

client = TestClient(app)

def make_valid_jpeg() -> bytes:
    image = Image.new("RGB", (16, 16), color="blue")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


@patch("vision_service.modules.food_analysis.service.detect_and_measure")
def test_vision_api_accepts_backend_payload(mock_detect_and_measure):
    """
    CONTRACT TEST: Simulates the exact payload sent by VisionServiceClient
    and verifies the Vision API accepts it without a 422 Unprocessable Entity error.
    """
    # 1. Setup realistic Mock
    mock_result = MagicMock()
    mock_result.foods = []
    mock_result.masks = []
    mock_result.image_width = 100
    mock_result.image_height = 100
    mock_result.depth_unit = "meters"
    # THE FIX: Provide a real numpy array instead of None
    mock_result.depth_map = np.ones((100, 100), dtype=np.float32)
    
    event_loop_threads = []
    inference_threads = []
    real_run_in_threadpool = __import__(
        "starlette.concurrency",
        fromlist=["run_in_threadpool"],
    ).run_in_threadpool

    async def track_threadpool_call(function, *args, **kwargs):
        event_loop_threads.append(threading.get_ident())
        return await real_run_in_threadpool(function, *args, **kwargs)

    def run_mock_inference(**kwargs):
        inference_threads.append(threading.get_ident())
        return mock_result

    mock_detect_and_measure.side_effect = run_mock_inference

    # 2. Simulate the exact payload sent by GroundingDINO Detector
    scale_map_payload = {
        "burger": {"thickness": 5.0, "diameter": 10.0},
        "fries": {"thickness": 1.0, "diameter": 2.0}
    }
    
    payload_data = {
        "labels": "burger,fries",
        "debug": "true",
        "scale_map": json.dumps(scale_map_payload) # Backend serializes this
    }
    
    image_bytes = make_valid_jpeg()
    files = {"file": ("test.jpg", image_bytes, "image/jpeg")}
    headers = {"x-api-token": "test-token"}

    # 3. Act
    with patch(
        "vision_service.modules.food_analysis.service.run_in_threadpool",
        side_effect=track_threadpool_call,
    ):
        response = client.post("/detect", data=payload_data, files=files, headers=headers)

    # 4. Assert
    assert client.get("/openapi.json").json()["info"]["version"] == "2.0.0"
    assert response.status_code == 200
    assert response.json()["request_id"] is not None
    assert "focal_length_px" not in response.json()
    mock_detect_and_measure.assert_called_once_with(
        image_bytes=image_bytes,
        labels=["burger", "fries"],
    )
    assert inference_threads
    assert event_loop_threads
    assert inference_threads[0] not in event_loop_threads

@patch("vision_service.modules.food_analysis.service.detect_and_measure")
def test_vision_api_rejects_invalid_scale_map_json(mock_detect_and_measure):
    """
    CONTRACT TEST: Ensures the API gracefully handles malformed JSON strings
    instead of crashing with an internal server error.
    """
    payload_data = {
        "labels": "burger,fries",
        "scale_map": "{invalid_json_string}" # Malformed JSON
    }
    
    files = {"file": ("test.jpg", make_valid_jpeg(), "image/jpeg")}
    headers = {"x-api-token": "test-token"}

    response = client.post("/detect", data=payload_data, files=files, headers=headers)

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid scale_map JSON format."

def test_vision_api_rejects_invalid_token():
    """
    SECURITY CONTRACT TEST: Ensures the endpoint blocks unauthorized requests.
    """
    payload_data = {"labels": "burger"}
    files = {"file": ("test.jpg", b"fake_image_bytes", "image/jpeg")}
    headers = {"x-api-token": "WRONG-TOKEN"}

    response = client.post("/detect", data=payload_data, files=files, headers=headers)

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid API token."


@pytest.mark.parametrize(
    ("filename", "content", "media_type", "expected_status"),
    [
        ("broken.jpg", b"not-an-image", "image/jpeg", 400),
        ("empty.jpg", b"", "image/jpeg", 400),
        ("wrong-type.png", make_valid_jpeg(), "image/png", 415),
        ("document.pdf", b"%PDF-1.7", "application/pdf", 415),
    ],
)
def test_vision_api_rejects_invalid_image_payloads(
    filename,
    content,
    media_type,
    expected_status,
):
    with patch("vision_service.modules.food_analysis.service.detect_and_measure") as mock_detect_and_measure:
        response = client.post(
            "/detect",
            files={"file": (filename, content, media_type)},
            data={"labels": "burger"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == expected_status
    mock_detect_and_measure.assert_not_called()
