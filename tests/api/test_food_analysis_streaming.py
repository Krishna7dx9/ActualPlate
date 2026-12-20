import base64
import json
from unittest.mock import patch

import cv2
import numpy as np
import pytest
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
        "mask_b64": base64.b64encode(b"\x89PNG\r\n\x1a\nfake-mask").decode("utf-8"),
    }]

    image_array = np.zeros((8, 8, 3), dtype=np.uint8)
    mask_array = np.full((8, 8), 255, dtype=np.uint8)
    encoded_preview = np.frombuffer(b"fake-preview", dtype=np.uint8)

    with (
        patch("backend.app.modules.food_analysis.service.recognize_foods", return_value=detected_foods),
        patch(
            "backend.app.modules.food_analysis.service.detect_geometry",
            return_value={"foods": foods_data, "depth_b64": "fake-depth"},
        ) as mock_detect_geometry,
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
    assert mock_detect_geometry.call_args.kwargs["validate_mask_payloads"] is False

    events = parse_sse_events(response.text)

    assert [event["step"] for event in events] == [
        "gemma", "gemma", "dino", "dino", "sam2",
        "depth", "volume", "nutrition", "nutrition", "complete",
    ]

    final_event = next(event for event in events if "final" in event)
    final_payload = final_event["final"]
    terminal_event = events[-1]

    assert final_event["step"] == "nutrition"
    assert final_event["status"] == "done"
    assert terminal_event["step"] == "complete"
    assert terminal_event["status"] == "done"
    assert terminal_event["outcome"] == "success"
    assert final_payload["total_detected"] == 1
    assert final_payload["vlm_output"] == detected_foods
    assert "mask_b64" not in final_payload["geometry"][0]


def test_stream_upload_emits_terminal_no_food_outcome(valid_image_bytes):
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

    assert [event["step"] for event in events] == [
        "gemma",
        "gemma",
        "complete",
    ]
    assert events[-1]["status"] == "done"
    assert events[-1]["outcome"] == "no_food"
    assert "No food was detected" in events[-1]["message"]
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
    assert events[-1]["step"] == "error"
    assert events[-1]["stage"] == "gemma"
    assert events[-1]["code"] == "food_recognition_unavailable"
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
    assert events[-1]["step"] == "error"
    assert events[-1]["stage"] == "dino"
    assert events[-1]["code"] == "vision_service_unavailable"
    assert events[-1]["status"] == "error"
    assert "temporarily unavailable" in events[-1]["message"]
    assert "private endpoint details" not in response.text





def test_stream_upload_emits_no_food_when_vision_finds_no_regions(valid_image_bytes):
    detected_foods = [{"search_query": "pizza"}]

    with (
        patch(
            "backend.app.modules.food_analysis.service.recognize_foods",
            return_value=detected_foods,
        ),
        patch(
            "backend.app.modules.food_analysis.service.detect_geometry",
            return_value={"foods": [], "depth_b64": ""},
        ),
        patch(
            "backend.app.modules.food_analysis.streaming._build_previews",
        ) as mock_previews,
        patch(
            "backend.app.modules.food_analysis.service.build_nutrition_results",
        ) as mock_nutrition,
    ):
        response = client.post(
            "/upload-image-stream",
            files={"file": ("meal.jpg", valid_image_bytes, "image/jpeg")},
        )

    events = parse_sse_events(response.text)
    assert events[-2]["step"] == "dino"
    assert events[-2]["status"] == "done"
    assert events[-1]["step"] == "complete"
    assert events[-1]["status"] == "done"
    assert events[-1]["outcome"] == "no_food"
    mock_previews.assert_not_called()
    mock_nutrition.assert_not_called()


def test_stream_upload_reports_safe_preview_failure(valid_image_bytes):
    detected_foods = [{"search_query": "pizza"}]
    foods_data = [{"label": "pizza", "volume_cm3": 120.0}]

    with (
        patch(
            "backend.app.modules.food_analysis.service.recognize_foods",
            return_value=detected_foods,
        ),
        patch(
            "backend.app.modules.food_analysis.service.detect_geometry",
            return_value={"foods": foods_data, "depth_b64": "depth"},
        ),
        patch(
            "backend.app.modules.food_analysis.streaming._build_previews",
            side_effect=RuntimeError("private preview details"),
        ),
    ):
        response = client.post(
            "/upload-image-stream",
            files={"file": ("meal.jpg", valid_image_bytes, "image/jpeg")},
        )

    events = parse_sse_events(response.text)
    assert events[-1]["step"] == "error"
    assert events[-1]["stage"] == "preview"
    assert events[-1]["code"] == "preview_generation_failed"
    assert events[-1]["status"] == "error"
    assert "private preview details" not in response.text


def test_stream_upload_reports_safe_nutrition_failure(valid_image_bytes):
    detected_foods = [{"search_query": "pizza"}]
    foods_data = [{"label": "pizza", "volume_cm3": 120.0}]

    with (
        patch(
            "backend.app.modules.food_analysis.service.recognize_foods",
            return_value=detected_foods,
        ),
        patch(
            "backend.app.modules.food_analysis.service.detect_geometry",
            return_value={"foods": foods_data, "depth_b64": "depth"},
        ),
        patch(
            "backend.app.modules.food_analysis.streaming._build_previews",
            return_value=("detection", "segmentation"),
        ),
        patch(
            "backend.app.modules.food_analysis.service.build_nutrition_results",
            side_effect=RuntimeError("private nutrition details"),
        ),
    ):
        response = client.post(
            "/upload-image-stream",
            files={"file": ("meal.jpg", valid_image_bytes, "image/jpeg")},
        )

    events = parse_sse_events(response.text)
    assert events[-1]["step"] == "error"
    assert events[-1]["stage"] == "nutrition"
    assert events[-1]["code"] == "nutrition_processing_failed"
    assert events[-1]["status"] == "error"
    assert "private nutrition details" not in response.text


def test_build_previews_skips_invalid_masks_and_keeps_valid_masks():
    from backend.app.modules.food_analysis.streaming import _build_previews

    image_array = np.zeros((8, 8, 3), dtype=np.uint8)
    mask_array = np.full((8, 8), 255, dtype=np.uint8)
    encoded_preview = np.frombuffer(b"preview", dtype=np.uint8)
    foods_data = [
        {"mask_b64": "not-base64!"},
        {"mask_b64": base64.b64encode(b"\x89PNG\r\n\x1a\nnot-an-image").decode("ascii")},
        {"mask_b64": base64.b64encode(b"\x89PNG\r\n\x1a\nvalid-mask").decode("ascii")},
    ]

    with (
        patch(
            "backend.app.modules.food_analysis.streaming.cv2.imdecode",
            side_effect=[image_array, None, mask_array],
        ) as mock_imdecode,
        patch(
            "backend.app.modules.food_analysis.streaming.cv2.imencode",
            return_value=(True, encoded_preview),
        ) as mock_imencode,
    ):
        detection_preview, segmentation_preview = _build_previews(
            b"encoded-image",
            foods_data,
        )

    assert mock_imdecode.call_count == 3
    assert mock_imencode.call_count == 2
    assert base64.b64decode(detection_preview) == b"preview"
    assert base64.b64decode(segmentation_preview) == b"preview"


def test_build_previews_rejects_undecodable_source_image():
    from backend.app.modules.food_analysis.streaming import _build_previews

    with patch(
        "backend.app.modules.food_analysis.streaming.cv2.imdecode",
        return_value=None,
    ):
        with pytest.raises(ValueError, match="could not be decoded"):
            _build_previews(b"invalid-image", [])


@pytest.mark.parametrize(
    "encode_result",
    [
        (False, np.array([1], dtype=np.uint8)),
        (True, None),
        (True, np.array([], dtype=np.uint8)),
    ],
)
def test_encode_jpeg_rejects_failed_or_empty_encoder_output(encode_result):
    from backend.app.modules.food_analysis.streaming import _encode_jpeg

    with patch(
        "backend.app.modules.food_analysis.streaming.cv2.imencode",
        return_value=encode_result,
    ):
        with pytest.raises(ValueError, match="Unable to encode image preview"):
            _encode_jpeg(np.zeros((2, 2, 3), dtype=np.uint8))

def test_decode_preview_mask_skips_opencv_decode_errors():
    from backend.app.modules.food_analysis.streaming import _decode_preview_mask

    valid_base64 = base64.b64encode(b"\x89PNG\r\n\x1a\nencoded-mask").decode("ascii")
    with patch(
        "backend.app.modules.food_analysis.streaming.cv2.imdecode",
        side_effect=cv2.error("decode failed"),
    ):
        assert _decode_preview_mask(valid_base64) is None


def test_build_previews_skips_resize_failure_and_processes_later_masks():
    from backend.app.modules.food_analysis.streaming import _build_previews

    image_array = np.zeros((8, 8, 3), dtype=np.uint8)
    small_mask = np.full((4, 4), 255, dtype=np.uint8)
    full_mask = np.full((8, 8), 255, dtype=np.uint8)
    encoded_preview = np.frombuffer(b"preview", dtype=np.uint8)
    foods_data = [
        {"mask_b64": base64.b64encode(b"\x89PNG\r\n\x1a\nsmall-mask").decode("ascii")},
        {"mask_b64": base64.b64encode(b"\x89PNG\r\n\x1a\nfull-mask").decode("ascii")},
    ]

    with (
        patch(
            "backend.app.modules.food_analysis.streaming.cv2.imdecode",
            side_effect=[image_array, small_mask, full_mask],
        ),
        patch(
            "backend.app.modules.food_analysis.streaming.cv2.resize",
            side_effect=cv2.error("resize failed"),
        ) as mock_resize,
        patch(
            "backend.app.modules.food_analysis.streaming.cv2.imencode",
            return_value=(True, encoded_preview),
        ) as mock_imencode,
    ):
        _build_previews(b"encoded-image", foods_data)

    mock_resize.assert_called_once()
    assert mock_imencode.call_count == 2
    detection_preview = mock_imencode.call_args_list[0].args[1]
    segmentation_preview = mock_imencode.call_args_list[1].args[1]
    assert not np.array_equal(detection_preview, segmentation_preview)



def test_vision_service_png_mask_round_trips_through_backend_preview_decoder():
    from backend.app.modules.food_analysis.streaming import _decode_preview_mask
    from vision_service.modules.food_analysis.serialization import encode_mask_png

    mask = np.zeros((7, 9), dtype=np.bool_)
    mask[2:6, 3:8] = True

    decoded = _decode_preview_mask(encode_mask_png(mask))

    assert decoded is not None
    assert decoded.shape == mask.shape
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded, mask.astype(np.uint8) * 255)
