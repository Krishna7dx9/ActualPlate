import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch, MagicMock
import io
import json
import os
import threading
import numpy as np
from PIL import Image
from starlette import formparsers

from vision_service.modules.food_analysis.contracts import validate_error_response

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
    assert set(response.json()) == {
        "foods",
        "image_width",
        "image_height",
        "depth_unit",
        "request_id",
        "depth_b64",
    }
    assert response.json()["foods"] == []
    assert response.json()["depth_unit"] == "meters"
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



def test_error_response_uses_stable_detail_field():
    response = client.post(
        "/detect",
        files={"file": ("meal.jpg", make_valid_jpeg(), "image/jpeg")},
        data={"labels": "burger", "scale_map": "{invalid-json"},
        headers={"x-api-token": "test-token"},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid scale_map JSON format."}
    assert validate_error_response(response.json()) == response.json()
    assert "error" not in response.json()


@pytest.mark.parametrize("processing_failure", [False, True])
def test_multipart_upload_spools_are_closed_after_success_and_failure(
    monkeypatch,
    processing_failure,
):
    opened_files = []
    real_spooled_temporary_file = formparsers.SpooledTemporaryFile

    # Generate a valid image larger than Starlette's in-memory spool threshold.
    # The parser must roll it to disk and close that backing file on both paths.
    rng = np.random.default_rng(7)
    large_image = Image.fromarray(
        rng.integers(0, 256, size=(1200, 1200, 3), dtype=np.uint8),
        mode="RGB",
    )
    large_buffer = io.BytesIO()
    large_image.save(large_buffer, format="PNG")
    large_image_bytes = large_buffer.getvalue()
    assert len(large_image_bytes) > 1024 * 1024

    def tracking_spooled_temporary_file(*args, **kwargs):
        uploaded_file = real_spooled_temporary_file(*args, **kwargs)
        opened_files.append(uploaded_file)
        return uploaded_file

    monkeypatch.setattr(
        formparsers,
        "SpooledTemporaryFile",
        tracking_spooled_temporary_file,
    )

    if processing_failure:
        mocked_service = patch(
            "vision_service.modules.food_analysis.router.service.analyze_food_image",
            new_callable=AsyncMock,
            side_effect=RuntimeError("private inference failure"),
        )
        expected_status = 500
    else:
        mocked_service = patch(
            "vision_service.modules.food_analysis.router.service.analyze_food_image",
            new_callable=AsyncMock,
            return_value={"foods": []},
        )
        expected_status = 200

    with mocked_service:
        response = client.post(
            "/detect",
            files={
                "file": (
                    "meal.jpg",
                    large_image_bytes,
                    "image/png",
                )
            },
            data={"labels": "burger"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == expected_status
    assert opened_files
    assert all(uploaded_file.closed for uploaded_file in opened_files)
    assert all(uploaded_file._rolled for uploaded_file in opened_files)
