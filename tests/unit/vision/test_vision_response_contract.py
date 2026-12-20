import base64
import io

import cv2
import numpy as np
import pytest

from vision_service.modules.food_analysis.contracts import (
    validate_detect_response,
    validate_error_response,
)


def _encode_png(array: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", array)
    assert success
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _encode_npz(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, arr=array)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _food_record(*, diagnostic: bool = False) -> dict:
    mask = np.array([[255, 0], [255, 0]], dtype=np.uint8)
    mask_payload = (
        _encode_npz((mask > 0).astype(np.uint8))
        if diagnostic
        else _encode_png(mask)
    )
    return {
        "label": "rice",
        "score": 0.97,
        "mask_pixels": 2,
        "depth_m": {"min": 1.0, "median": 1.2, "max": 1.4},
        "bbox": [0.0, 0.0, 2.0, 2.0],
        "mask_b64": mask_payload,
        "volume_cm3": 12.5,
        "volume_status": "valid",
        "scale_factor_applied": 0.1,
    }


def _valid_response(*, include_arrays: bool = False, with_food: bool = True) -> dict:
    response = {
        "foods": [_food_record(diagnostic=include_arrays)] if with_food else [],
        "image_width": 2,
        "image_height": 2,
        "depth_unit": "meters",
        "request_id": "vision-contract-test",
        "depth_b64": (
            _encode_png(np.zeros((2, 2, 3), dtype=np.uint8))
            if with_food
            else None
        ),
    }
    if include_arrays:
        response["depth_map_b64"] = (
            _encode_npz(np.array([[1.0, 1.1], [1.2, 1.3]], dtype=np.float32))
            if with_food
            else None
        )
    return response


def test_valid_normal_response_matches_backend_contract():
    response = _valid_response()

    assert validate_detect_response(response, include_arrays=False) is response


def test_valid_no_food_response_allows_null_depth_preview():
    response = _valid_response(with_food=False)

    assert validate_detect_response(response, include_arrays=False) is response


def test_valid_diagnostic_response_accepts_npz_mask_and_metric_depth():
    response = _valid_response(include_arrays=True)

    assert validate_detect_response(response, include_arrays=True) is response


def test_valid_empty_diagnostic_response_has_explicit_null_depth_map():
    response = _valid_response(include_arrays=True, with_food=False)

    assert validate_detect_response(response, include_arrays=True) is response


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("image_width", True),
        ("image_height", 0),
        ("depth_unit", "cm"),
        ("request_id", "invalid request id"),
        ("foods", {}),
    ],
)
def test_invalid_top_level_response_fields_are_rejected(field, value):
    response = _valid_response()
    response[field] = value

    with pytest.raises(ValueError):
        validate_detect_response(response, include_arrays=False)


def test_normal_response_rejects_diagnostic_only_field():
    response = _valid_response(include_arrays=True)

    with pytest.raises(ValueError, match="fields"):
        validate_detect_response(response, include_arrays=False)


def test_response_rejects_oversized_source_dimensions_before_payload_decode():
    response = _valid_response()
    response["image_width"] = 8192
    response["image_height"] = 8192

    with pytest.raises(ValueError, match="supported limits"):
        validate_detect_response(response, include_arrays=False)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("label", " "),
        ("label", "rice,beans"),
        ("score", float("nan")),
        ("score", True),
        ("mask_pixels", 0),
        ("depth_m", {"min": 1.2, "median": 1.1, "max": 1.3}),
        ("bbox", [0.0, 0.0, 3.0, 2.0]),
        ("volume_status", "unknown"),
        ("volume_cm3", 0.0),
    ],
)
def test_invalid_food_records_are_rejected(field, value):
    response = _valid_response()
    response["foods"][0][field] = value

    with pytest.raises(ValueError):
        validate_detect_response(response, include_arrays=False)


def test_valid_unreliable_volume_uses_null_volume_and_reason():
    response = _valid_response()
    food = response["foods"][0]
    food["volume_cm3"] = None
    food["volume_status"] = "unreliable"
    food["volume_error"] = "Insufficient valid depth pixels."
    food.pop("scale_factor_applied")

    assert validate_detect_response(response, include_arrays=False) is response


def test_unreliable_volume_rejects_non_null_value():
    response = _valid_response()
    food = response["foods"][0]
    food["volume_status"] = "unreliable"
    food["volume_error"] = "Missing physical scale."

    with pytest.raises(ValueError, match="must be null"):
        validate_detect_response(response, include_arrays=False)


def test_valid_volume_requires_cm_per_pixel_scale_factor():
    response = _valid_response()
    response["foods"][0].pop("scale_factor_applied")

    with pytest.raises(ValueError, match="scale"):
        validate_detect_response(response, include_arrays=False)


def test_png_mask_must_match_declared_foreground_pixel_count():
    response = _valid_response()
    response["foods"][0]["mask_pixels"] = 3

    with pytest.raises(ValueError, match="mask_pixels"):
        validate_detect_response(response, include_arrays=False)


def test_png_mask_must_be_grayscale_binary_and_source_sized():
    response = _valid_response()
    response["foods"][0]["mask_b64"] = _encode_png(
        np.array([[0, 127], [255, 0]], dtype=np.uint8)
    )

    with pytest.raises(ValueError, match="binary grayscale"):
        validate_detect_response(response, include_arrays=False)


def test_depth_preview_must_be_source_sized_rgb_png():
    response = _valid_response()
    response["depth_b64"] = _encode_png(np.zeros((1, 2, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="dimensions"):
        validate_detect_response(response, include_arrays=False)


def test_depth_preview_cannot_be_missing_when_food_records_exist():
    response = _valid_response()
    response["depth_b64"] = None

    with pytest.raises(ValueError, match="required"):
        validate_detect_response(response, include_arrays=False)


def test_diagnostic_depth_and_mask_payloads_must_share_dimensions():
    response = _valid_response(include_arrays=True)
    response["depth_map_b64"] = _encode_npz(
        np.ones((1, 2), dtype=np.float32)
    )

    with pytest.raises(ValueError, match="dimensions must match"):
        validate_detect_response(response, include_arrays=True)


def test_diagnostic_depth_requires_float32_metric_values():
    response = _valid_response(include_arrays=True)
    response["depth_map_b64"] = _encode_npz(
        np.ones((2, 2), dtype=np.uint8)
    )

    with pytest.raises(ValueError, match="positive float32 meters"):
        validate_detect_response(response, include_arrays=True)


@pytest.mark.parametrize("payload", [None, {}, {"error": "old format"}, {"detail": ""}])
def test_error_response_requires_non_empty_detail(payload):
    with pytest.raises(ValueError):
        validate_error_response(payload)


def test_valid_error_response_matches_backend_expectation():
    response = {"detail": "Vision inference could not be completed."}

    assert validate_error_response(response) is response
