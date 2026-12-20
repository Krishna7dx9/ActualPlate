import base64
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import requests

from backend.app.integrations.vision_service_client import (
    VisionServiceClient,
    VisionServiceError,
    _validate_error_response,
)


def build_client(monkeypatch):
    monkeypatch.setenv("VISION_INFERENCE_ENDPOINT", "https://vision.example")
    monkeypatch.setenv("VISION_API_TOKEN", "test-token")
    monkeypatch.setenv("VISION_SERVICE_CONNECT_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("VISION_SERVICE_READ_TIMEOUT_SECONDS", "45")
    return VisionServiceClient()


def _encode_png_payload(array):
    success, encoded = cv2.imencode(".png", array)
    assert success
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _valid_empty_response(*, width=2, height=2):
    return {
        "foods": [],
        "image_width": width,
        "image_height": height,
        "depth_unit": "meters",
        "request_id": "backend-contract-test",
        "depth_b64": None,
    }


@pytest.mark.parametrize("token", ["", " ", "\t"])
def test_client_requires_a_nonblank_vision_api_token(monkeypatch, token):
    monkeypatch.setenv("VISION_INFERENCE_ENDPOINT", "https://vision.example")
    monkeypatch.setenv("VISION_API_TOKEN", token)

    with pytest.raises(ValueError, match="VISION_API_TOKEN"):
        VisionServiceClient()


def test_detect_sends_original_bytes_as_multipart_with_configured_timeout(monkeypatch):
    client = build_client(monkeypatch)
    image_bytes = b"original-png-content"

    response = MagicMock()
    expected_response = _valid_empty_response()
    response.json.return_value = expected_response

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ) as mock_post:
        result = client.detect(
            image_bytes=image_bytes,
            labels=["pizza"],
            media_type="image/png",
            scale_map={"pizza": {"diameter": 12.0}},
        )

    assert result == expected_response
    response.raise_for_status.assert_called_once_with()

    request_kwargs = mock_post.call_args.kwargs
    assert mock_post.call_args.args == ("https://vision.example/detect",)
    assert request_kwargs["files"]["file"] == (
        "upload",
        image_bytes,
        "image/png",
    )
    assert request_kwargs["data"] == {
        "labels": "pizza",
        "scale_map": '{"pizza": {"diameter": 12.0}}',
    }
    assert request_kwargs["headers"] == {"x-api-token": "test-token"}
    assert request_kwargs["timeout"] == (2.5, 45.0)


def test_detect_maps_timeout_to_safe_service_error(monkeypatch):
    client = build_client(monkeypatch)

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        side_effect=requests.Timeout("private endpoint details"),
    ):
        with pytest.raises(VisionServiceError, match="timed out") as exc_info:
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")

    assert "private endpoint details" not in str(exc_info.value)


def test_detect_maps_http_errors_without_exposing_response_body(monkeypatch):
    client = build_client(monkeypatch)
    response = MagicMock()
    response.status_code = 502
    http_error = requests.HTTPError("upstream secret response", response=response)

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
    ) as mock_post:
        mock_post.return_value.raise_for_status.side_effect = http_error

        with pytest.raises(VisionServiceError, match="unsuccessful response") as exc_info:
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")

    assert "upstream secret response" not in str(exc_info.value)


def test_detect_maps_connection_errors_to_safe_service_error(monkeypatch):
    client = build_client(monkeypatch)

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        side_effect=requests.ConnectionError("private endpoint details"),
    ):
        with pytest.raises(VisionServiceError, match="Unable to complete") as exc_info:
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")

    assert "private endpoint details" not in str(exc_info.value)


def test_detect_rejects_invalid_json_response(monkeypatch):
    client = build_client(monkeypatch)
    response = MagicMock()
    response.json.side_effect = ValueError("invalid json")

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ):
        with pytest.raises(VisionServiceError, match="Unable to complete"):
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")


def test_detect_rejects_non_object_response(monkeypatch):
    client = build_client(monkeypatch)
    response = MagicMock()
    response.json.return_value = ["not", "an", "object"]

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ):
        with pytest.raises(VisionServiceError, match="invalid response"):
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")


def test_detect_fails_safely_when_endpoint_is_not_configured(monkeypatch):
    monkeypatch.setenv("VISION_INFERENCE_ENDPOINT", "")
    monkeypatch.setenv("VISION_API_TOKEN", "test-token")
    client = VisionServiceClient()

    with pytest.raises(VisionServiceError, match="endpoint is not configured"):
        client.detect(b"image-bytes", ["pizza"], "image/jpeg")


def test_detect_rejects_empty_image_bytes(monkeypatch):
    client = build_client(monkeypatch)

    with pytest.raises(ValueError, match="image_bytes"):
        client.detect(b"", ["pizza"], "image/jpeg")


def test_detect_rejects_response_missing_foods_collection(monkeypatch):
    client = build_client(monkeypatch)
    response = MagicMock()
    response.json.return_value = {"unexpected": []}

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ):
        with pytest.raises(VisionServiceError, match="invalid response"):
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")


def _encode_png_mask(mask: np.ndarray | None = None) -> str:
    if mask is None:
        mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    success, encoded = cv2.imencode(".png", mask)
    assert success
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _valid_food_record(**overrides):
    record = {
        "label": "pizza",
        "score": 0.95,
        "mask_pixels": 2,
        "depth_m": {"min": 1.0, "median": 1.5, "max": 2.0},
        "bbox": [0.0, 0.0, 2.0, 2.0],
        "volume_cm3": 12.5,
        "volume_status": "valid",
        "scale_factor_applied": 0.1,
        "mask_b64": _encode_png_mask(
            np.array([[255, 0], [255, 0]], dtype=np.uint8)
        ),
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize(
    "food_record",
    [
        _valid_food_record(volume_cm3=0.0),
        _valid_food_record(volume_cm3=-1.0),
        _valid_food_record(volume_cm3=float("nan")),
        _valid_food_record(volume_cm3=float("inf")),
        _valid_food_record(volume_cm3=True),
        _valid_food_record(mask_b64=None),
        _valid_food_record(mask_b64="not base64!"),
        _valid_food_record(mask_b64=base64.b64encode(b"not-a-png").decode("ascii")),
        _valid_food_record(
            mask_b64=_encode_png_mask(
                np.array([[0, 127], [255, 0]], dtype=np.uint8)
            )
        ),
        _valid_food_record(label=" "),
        _valid_food_record(volume_status="unknown"),
    ],
)
def test_detect_rejects_invalid_food_records_from_worker(monkeypatch, food_record):
    client = build_client(monkeypatch)
    response = MagicMock()
    response_payload = _valid_empty_response()
    response_payload["foods"] = [food_record]
    response_payload["depth_b64"] = _encode_png_payload(
        np.zeros((2, 2, 3), dtype=np.uint8)
    )
    response.json.return_value = response_payload

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ):
        with pytest.raises(VisionServiceError, match="invalid response"):
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")


def test_detect_accepts_unavailable_volume_with_null_value(monkeypatch):
    client = build_client(monkeypatch)
    response = MagicMock()
    unreliable_food = _valid_food_record(
        volume_cm3=None,
        volume_status="unreliable",
        volume_error="No valid scale available.",
    )
    unreliable_food.pop("scale_factor_applied")
    response.json.return_value = {
        **_valid_empty_response(),
        "foods": [unreliable_food],
        "depth_b64": _encode_png_payload(np.zeros((2, 2, 3), dtype=np.uint8)),
    }

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ):
        result = client.detect(b"image-bytes", ["pizza"], "image/jpeg")

    assert result["foods"][0]["volume_cm3"] is None
    assert result["foods"][0]["volume_status"] == "unreliable"


def test_detect_skips_mask_payload_validation_when_masks_are_preview_only(
    monkeypatch,
):
    client = build_client(monkeypatch)
    response = MagicMock()
    response.json.return_value = {
        **_valid_empty_response(),
        "foods": [
            _valid_food_record(mask_b64="not base64!"),
            _valid_food_record(mask_b64=None),
        ],
        "depth_b64": _encode_png_payload(np.zeros((2, 2, 3), dtype=np.uint8)),
    }

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ):
        result = client.detect(
            b"image-bytes",
            ["pizza"],
            "image/jpeg",
            validate_mask_payloads=False,
        )

    assert len(result["foods"]) == 2



def test_detect_accepts_binary_png_mask_with_matching_source_dimensions(monkeypatch):
    client = build_client(monkeypatch)
    response = MagicMock()
    response.json.return_value = {
        **_valid_empty_response(),
        "foods": [_valid_food_record()],
        "depth_b64": _encode_png_payload(np.zeros((2, 2, 3), dtype=np.uint8)),
    }

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ):
        result = client.detect(b"image-bytes", ["pizza"], "image/jpeg")

    assert result["foods"][0]["label"] == "pizza"


def test_detect_rejects_mask_dimensions_that_do_not_match_source(monkeypatch):
    client = build_client(monkeypatch)
    response = MagicMock()
    response.json.return_value = {
        **_valid_empty_response(width=12, height=12),
        "foods": [_valid_food_record()],
        "depth_b64": _encode_png_payload(np.zeros((12, 12, 3), dtype=np.uint8)),
    }

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ):
        with pytest.raises(VisionServiceError, match="invalid response"):
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")


def test_detect_rejects_incomplete_source_dimensions_when_provided(monkeypatch):
    client = build_client(monkeypatch)
    response = MagicMock()
    response.json.return_value = {
        "foods": [_valid_food_record()],
        "image_width": 2,
        "depth_unit": "meters",
        "request_id": "incomplete-contract-test",
        "depth_b64": _encode_png_payload(np.zeros((2, 2, 3), dtype=np.uint8)),
    }

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
        return_value=response,
    ):
        with pytest.raises(VisionServiceError, match="invalid response"):
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")



@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"error": "legacy worker error"},
        {"detail": ""},
        {"detail": 500},
        {"detail": "safe", "debug": "private"},
    ],
)
def test_error_response_rejects_fields_outside_backend_contract(payload):
    with pytest.raises(ValueError):
        _validate_error_response(payload)


def test_error_response_accepts_fastapi_detail_shape():
    _validate_error_response(
        {"detail": "Vision inference could not be completed."}
    )


def test_http_error_with_invalid_body_remains_a_safe_backend_error(monkeypatch):
    client = build_client(monkeypatch)
    response = MagicMock()
    response.status_code = 500
    response.json.return_value = {"error": "private worker detail"}
    http_error = requests.HTTPError("private worker detail", response=response)

    with patch(
        "backend.app.integrations.vision_service_client.requests.post",
    ) as mock_post:
        mock_post.return_value.raise_for_status.side_effect = http_error
        with pytest.raises(VisionServiceError) as exc_info:
            client.detect(b"image-bytes", ["pizza"], "image/jpeg")

    assert "private worker detail" not in str(exc_info.value)
