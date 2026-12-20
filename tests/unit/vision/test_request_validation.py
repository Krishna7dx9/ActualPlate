import io
import json
import os
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ["VISION_API_TOKEN"] = "test-token"

from vision_service.main import app
from vision_service.modules.food_analysis import validation
from vision_service.modules.food_analysis.validation import (
    VisionInputValidationError,
    parse_food_labels,
    parse_scale_map,
    validate_focal_px,
    validate_request_fields,
    validate_uploaded_image,
    validate_upload_size,
)
from vision_service.modules.food_analysis import router as router_module


client = TestClient(app)


def make_image(image_format: str, size: tuple[int, int] = (16, 16)) -> bytes:
    image = Image.new("RGB", size, color="blue")
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("image_format", "media_type"),
    [
        ("JPEG", "image/jpeg"),
        ("PNG", "image/png"),
        ("WEBP", "image/webp"),
    ],
)
def test_detect_preserves_supported_image_bytes_and_format(
    image_format,
    media_type,
):
    image_bytes = make_image(image_format)

    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
        return_value={"foods": []},
    ) as analyze:
        response = client.post(
            "/detect",
            files={"file": ("upload.bin", image_bytes, media_type)},
            data={"labels": "Chicken   tikka"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 200
    analyze.assert_awaited_once()
    assert analyze.await_args.kwargs["image_bytes"] == image_bytes
    assert analyze.await_args.kwargs["labels"] == ["Chicken tikka"]


def test_detect_keeps_missing_physical_measurements_unavailable():
    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
        return_value={"foods": []},
    ) as analyze:
        response = client.post(
            "/detect",
            files={"file": ("meal.jpg", make_image("JPEG"), "image/jpeg")},
            data={
                "labels": "rice",
                "scale_map": json.dumps({"rice": {"diameter": 12.0}}),
            },
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 200
    assert analyze.await_args.kwargs["scale_map"] == {
        "rice": {"diameter": 12.0, "thickness": None}
    }


def test_detect_rejects_empty_image_before_inference():
    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
    ) as analyze:
        response = client.post(
            "/detect",
            files={"file": ("empty.bin", b"", "")},
            data={"labels": "rice"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 400
    assert response.json() == {"detail": "Uploaded file is empty."}
    analyze.assert_not_awaited()


@pytest.mark.parametrize(
    ("filename", "content", "media_type", "expected_status"),
    [
        ("broken.jpg", b"not-an-image", "image/jpeg", 400),
        ("photo.jpg", make_image("PNG"), "image/jpeg", 415),
        ("photo.png", make_image("JPEG"), "image/png", 415),
        ("document.bmp", make_image("BMP"), "image/bmp", 415),
        ("unsupported-format.bmp", make_image("BMP"), "image/png", 415),
    ],
)
def test_detect_rejects_corrupt_unsupported_or_mismatched_images(
    filename,
    content,
    media_type,
    expected_status,
):
    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
    ) as analyze:
        response = client.post(
            "/detect",
            files={"file": (filename, content, media_type)},
            data={"labels": "rice"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == expected_status
    analyze.assert_not_awaited()


def test_detect_rejects_oversized_upload_before_decoding(monkeypatch):
    image_bytes = make_image("PNG")
    monkeypatch.setattr(
        validation,
        "MAX_IMAGE_UPLOAD_BYTES",
        len(image_bytes) - 1,
    )
    monkeypatch.setattr(
        router_module,
        "MAX_IMAGE_UPLOAD_BYTES",
        len(image_bytes) - 1,
    )

    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
    ) as analyze:
        response = client.post(
            "/detect",
            files={"file": ("meal.png", image_bytes, "image/png")},
            data={"labels": "rice"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 413
    assert response.json() == {
        "detail": "Image upload exceeds the maximum allowed size."
    }
    analyze.assert_not_awaited()


def test_upload_size_validation_rejects_empty_and_oversized_inputs(monkeypatch):
    monkeypatch.setattr(validation, "MAX_IMAGE_UPLOAD_BYTES", 10)

    with pytest.raises(VisionInputValidationError) as empty_error:
        validate_upload_size(0)
    assert empty_error.value.status_code == 400

    with pytest.raises(VisionInputValidationError) as oversized_error:
        validate_upload_size(11)
    assert oversized_error.value.status_code == 413


@pytest.mark.parametrize(
    ("setting", "image_size"),
    [
        ("MAX_IMAGE_WIDTH", (17, 16)),
        ("MAX_IMAGE_HEIGHT", (16, 17)),
        ("MAX_IMAGE_PIXEL_COUNT", (10, 10)),
    ],
)
def test_uploaded_image_rejects_dimension_and_pixel_limit_violations(
    monkeypatch,
    setting,
    image_size,
):
    monkeypatch.setattr(
        validation,
        setting,
        99 if setting == "MAX_IMAGE_PIXEL_COUNT" else 16,
    )
    image_bytes = make_image("PNG", image_size)

    with pytest.raises(VisionInputValidationError) as exc_info:
        validate_uploaded_image(image_bytes, "image/png")

    assert exc_info.value.status_code == 413
    assert "dimensions" in exc_info.value.detail


def test_uploaded_image_maps_decompression_bomb_to_payload_too_large(monkeypatch):
    def raise_decompression_bomb(_image_file):
        raise Image.DecompressionBombError("internal decoder detail")

    monkeypatch.setattr(validation.Image, "open", raise_decompression_bomb)

    with pytest.raises(VisionInputValidationError) as exc_info:
        validate_uploaded_image(b"some-image-bytes", "image/png")

    assert exc_info.value.status_code == 413
    assert exc_info.value.detail == "Image exceeds safe decompression limits."
    assert "internal decoder detail" not in str(exc_info.value)


def test_uploaded_image_rejects_unsupported_declared_media_type():
    with pytest.raises(VisionInputValidationError) as exc_info:
        validate_uploaded_image(make_image("PNG"), "application/octet-stream")

    assert exc_info.value.status_code == 415


def test_food_labels_are_trimmed_and_internal_whitespace_is_normalized():
    assert parse_food_labels("  Chicken   tikka , Rice ") == [
        "Chicken tikka",
        "Rice",
    ]


@pytest.mark.parametrize(
    "raw_labels",
    [
        "",
        "   ",
        ",rice",
        "rice,",
        "rice,,beans",
        "rice,RICE",
        "x" * 101,
        "rice\nbeans",
    ],
)
def test_food_labels_reject_blank_invalid_or_duplicate_values(raw_labels):
    with pytest.raises(VisionInputValidationError):
        parse_food_labels(raw_labels)


@pytest.mark.parametrize(
    "value",
    [0, -1, float("nan"), float("inf"), float("-inf"), True, "invalid"],
)
def test_focal_px_rejects_non_positive_non_finite_or_non_numeric_values(value):
    with pytest.raises(VisionInputValidationError):
        validate_focal_px(value)


def test_focal_px_allows_omission_and_normalizes_valid_number():
    assert validate_focal_px(None) is None
    assert validate_focal_px(35) == 35.0


@pytest.mark.parametrize(
    "scale_map",
    [
        [],
        {" ": {"diameter": 2.0}},
        {"burger": "invalid"},
        {"burger": {"diameter": 2.0, "depth": 3.0}},
        {"burger": {"diameter": 0}},
        {"burger": {"diameter": -2}},
        {"burger": {"diameter": float("nan")}},
        {"burger": {"thickness": float("inf")}},
        {"burger": {"diameter": True}},
        {"burger": {"diameter": "10"}},
        {"Burger": {}, " burger ": {}},
    ],
)
def test_scale_map_rejects_invalid_keys_structures_and_measurements(scale_map):
    with pytest.raises(VisionInputValidationError):
        validation.validate_scale_map(scale_map)


def test_scale_map_keeps_missing_measurements_missing_without_inventing_values():
    assert validation.validate_scale_map(
        {"Burger": {"diameter": 12.5}}
    ) == {
        "burger": {
            "diameter": 12.5,
            "thickness": None,
        }
    }
    assert validation.validate_scale_map({"rice": {}}) == {
        "rice": {
            "diameter": None,
            "thickness": None,
        }
    }


@pytest.mark.parametrize(
    "raw_scale_map",
    [
        "{invalid-json}",
        "[]",
        '{"burger":{"diameter":2,"diameter":3}}',
        '{"burger":{"diameter":NaN}}',
        '{"burger":{"thickness":Infinity}}',
    ],
)
def test_scale_map_parser_rejects_malformed_or_non_standard_json(raw_scale_map):
    with pytest.raises(VisionInputValidationError):
        parse_scale_map(raw_scale_map)


def test_scale_map_parser_allows_an_omitted_value():
    assert parse_scale_map(None) == {}
    assert parse_scale_map("") == {}


def test_request_validation_rejects_unknown_and_duplicate_form_fields():
    class FormDataStub:
        def __init__(self, values):
            self.values = values

        def keys(self):
            return self.values.keys()

        def getlist(self, name):
            value = self.values.get(name, [])
            return value if isinstance(value, list) else [value]

    with pytest.raises(VisionInputValidationError):
        validate_request_fields(
            FormDataStub(
                {
                    "file": [object()],
                    "labels": ["rice"],
                    "unexpected": ["x"],
                }
            )
        )

    with pytest.raises(VisionInputValidationError):
        validate_request_fields(
            FormDataStub({"file": [object()], "labels": ["rice", "beans"]})
        )


def test_detect_rejects_unsupported_multipart_fields_before_inference():
    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
    ) as analyze:
        response = client.post(
            "/detect",
            files={"file": ("meal.jpg", make_image("JPEG"), "image/jpeg")},
            data={"labels": "rice", "unexpected": "value"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 400
    assert response.json() == {"detail": "Request contains unsupported fields."}
    analyze.assert_not_awaited()


@pytest.mark.parametrize("focal_px", ["0", "-1", "nan", "inf"])
def test_detect_rejects_invalid_focal_override_before_inference(focal_px):
    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
    ) as analyze:
        response = client.post(
            "/detect",
            files={"file": ("meal.jpg", make_image("JPEG"), "image/jpeg")},
            data={"labels": "rice", "focal_px": focal_px},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 400
    analyze.assert_not_awaited()


def test_detect_rejects_malformed_scale_measurements_before_inference():
    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
    ) as analyze:
        response = client.post(
            "/detect",
            files={"file": ("meal.jpg", make_image("JPEG"), "image/jpeg")},
            data={
                "labels": "rice",
                "scale_map": json.dumps({"rice": {"diameter": 4, "unknown": 5}}),
            },
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 400
    analyze.assert_not_awaited()


def test_detect_returns_4xx_for_unparseable_focal_input():
    response = client.post(
        "/detect",
        files={"file": ("meal.jpg", make_image("JPEG"), "image/jpeg")},
        data={"labels": "rice", "focal_px": "not-a-number"},
        headers={"x-api-token": "test-token"},
    )

    assert response.status_code == 422
