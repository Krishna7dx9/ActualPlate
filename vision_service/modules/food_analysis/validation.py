import io
import json
from typing import Any

from PIL import Image, UnidentifiedImageError

from vision_service.config import (
    MAX_FOOD_LABEL_LENGTH,
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_PIXEL_COUNT,
    MAX_IMAGE_UPLOAD_BYTES,
    MAX_IMAGE_WIDTH,
    SUPPORTED_MEDIA_TYPES,
)
from vision_service.modules.food_analysis.contracts import is_positive_finite_number
from vision_service.modules.food_analysis.types import ScaleMap


_ALLOWED_FORM_FIELDS = frozenset(
    {
        "file",
        "labels",
        "include_arrays",
        "debug",
        "focal_px",
        "scale_map",
    }
)
_SCALAR_FORM_FIELDS = _ALLOWED_FORM_FIELDS - {"file"}
_ALLOWED_SCALE_MEASUREMENTS = frozenset({"diameter", "thickness"})


class VisionInputValidationError(ValueError):
    """Framework-independent validation failure with an HTTP mapping."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class _DuplicateJSONKeyError(ValueError):
    """Raised when a JSON object repeats a key."""


def validate_request_fields(form_data: Any) -> None:
    """Reject unknown multipart fields and repeated scalar fields."""
    try:
        supplied_fields = set(form_data.keys())
        getlist = form_data.getlist
    except AttributeError as exc:
        raise VisionInputValidationError(
            status_code=400,
            detail="Malformed multipart request.",
        ) from exc

    if supplied_fields - _ALLOWED_FORM_FIELDS:
        raise VisionInputValidationError(
            status_code=400,
            detail="Request contains unsupported fields.",
        )

    if len(getlist("file")) != 1:
        raise VisionInputValidationError(
            status_code=400,
            detail="Exactly one image file must be provided.",
        )

    for field_name in _SCALAR_FORM_FIELDS:
        if len(getlist(field_name)) > 1:
            raise VisionInputValidationError(
                status_code=400,
                detail=f"Request field '{field_name}' must be supplied at most once.",
            )


def validate_upload_size(upload_size: object) -> None:
    """Reject invalid, empty, or oversized upload byte counts."""
    if (
        not isinstance(upload_size, int)
        or isinstance(upload_size, bool)
        or upload_size < 0
    ):
        raise VisionInputValidationError(
            status_code=400,
            detail="Invalid uploaded file size.",
        )
    if upload_size == 0:
        raise VisionInputValidationError(
            status_code=400,
            detail="Uploaded file is empty.",
        )
    if upload_size > MAX_IMAGE_UPLOAD_BYTES:
        raise VisionInputValidationError(
            status_code=413,
            detail="Image upload exceeds the maximum allowed size.",
        )


def parse_food_labels(raw_labels: str) -> list[str]:
    """Normalize comma-delimited labels and reject empty or duplicate entries."""
    if not isinstance(raw_labels, str) or not raw_labels.strip():
        raise VisionInputValidationError(
            status_code=400,
            detail="At least one food label must be provided.",
        )

    raw_parts = raw_labels.split(",")
    if any(not part.strip() or not part.isprintable() for part in raw_parts):
        raise VisionInputValidationError(
            status_code=400,
            detail="Food labels must not contain blank or invalid entries.",
        )

    labels = [" ".join(part.split()) for part in raw_parts]
    seen_labels: set[str] = set()
    for label in labels:
        if len(label) > MAX_FOOD_LABEL_LENGTH:
            raise VisionInputValidationError(
                status_code=400,
                detail="Food labels contain an invalid value.",
            )

        normalized_label = label.casefold()
        if normalized_label in seen_labels:
            raise VisionInputValidationError(
                status_code=400,
                detail="Food labels must not contain duplicates.",
            )
        seen_labels.add(normalized_label)

    return labels


def validate_focal_px(value: object) -> float | None:
    """Accept an omitted focal override or a positive finite numeric value."""
    if value is None:
        return None
    if not is_positive_finite_number(value):
        raise VisionInputValidationError(
            status_code=400,
            detail="focal_px must be a positive finite number when supplied.",
        )
    return float(value)


def validate_scale_map(parsed_scale_map: object) -> ScaleMap:
    """Validate and normalize optional per-food physical measurements."""
    if not isinstance(parsed_scale_map, dict):
        raise VisionInputValidationError(
            status_code=400,
            detail="scale_map must be a JSON object.",
        )

    validated: ScaleMap = {}
    seen_labels: set[str] = set()

    for label, measurements in parsed_scale_map.items():
        raw_label = label if isinstance(label, str) else ""
        normalized_label = " ".join(raw_label.split())
        normalized_key = normalized_label.casefold()

        if (
            not raw_label.isprintable()
            or not normalized_label
            or len(normalized_label) > MAX_FOOD_LABEL_LENGTH
            or not isinstance(measurements, dict)
        ):
            raise VisionInputValidationError(
                status_code=400,
                detail="scale_map contains an invalid food entry.",
            )

        if normalized_key in seen_labels:
            raise VisionInputValidationError(
                status_code=400,
                detail="scale_map contains duplicate normalized food labels.",
            )
        seen_labels.add(normalized_key)

        unsupported_measurements = (
            set(measurements.keys()) - _ALLOWED_SCALE_MEASUREMENTS
        )
        if unsupported_measurements:
            raise VisionInputValidationError(
                status_code=400,
                detail="scale_map contains unsupported measurement fields.",
            )

        normalized_measurements: dict[str, float | None] = {}
        for measurement_name in ("diameter", "thickness"):
            value = measurements.get(measurement_name)

            # Missing or explicitly null measurements remain unavailable.
            # The application layer must not manufacture physical dimensions.
            if value is None:
                normalized_measurements[measurement_name] = None
            elif is_positive_finite_number(value):
                normalized_measurements[measurement_name] = float(value)
            else:
                raise VisionInputValidationError(
                    status_code=400,
                    detail=(
                        "scale_map measurements must be positive finite "
                        "numbers when supplied."
                    ),
                )

        validated[normalized_label.lower()] = normalized_measurements

    return validated


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict:
    """Build JSON objects while rejecting duplicate keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKeyError("Duplicate JSON object key.")
        result[key] = value
    return result


def _reject_non_standard_json_constant(value: str) -> None:
    """Reject non-standard NaN and Infinity JSON tokens."""
    raise ValueError(f"Non-standard JSON constant: {value}.")


def parse_scale_map(raw_scale_map: str | None) -> ScaleMap:
    """Parse strict JSON scale-map data without changing the API contract."""
    if raw_scale_map is None or raw_scale_map == "":
        return {}
    try:
        parsed = json.loads(
            raw_scale_map,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_non_standard_json_constant,
        )
    except (json.JSONDecodeError, _DuplicateJSONKeyError, ValueError) as exc:
        raise VisionInputValidationError(
            status_code=400,
            detail="Invalid scale_map JSON format.",
        ) from exc
    return validate_scale_map(parsed)


def validate_uploaded_image(
    image_bytes: bytes,
    declared_media_type: str,
) -> None:
    """Validate image bytes, format, dimensions and full decodability."""
    validate_upload_size(len(image_bytes))

    if declared_media_type not in SUPPORTED_MEDIA_TYPES.values():
        raise VisionInputValidationError(
            status_code=415,
            detail="Unsupported image media type.",
        )

    try:
        # Pillow's process-wide warning filters are not changed here. The
        # explicit application pixel limit rejects warned-about dimensions
        # before decode; Pillow's hard decompression-bomb exception is mapped
        # below as a second defensive check.
        with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
            actual_media_type = SUPPORTED_MEDIA_TYPES.get(uploaded_image.format)
            if actual_media_type is None:
                raise VisionInputValidationError(
                    status_code=415,
                    detail="Unsupported image format.",
                )
            if actual_media_type != declared_media_type:
                raise VisionInputValidationError(
                    status_code=415,
                    detail="Image content does not match the declared media type.",
                )

            width, height = uploaded_image.size
            if (
                width <= 0
                or height <= 0
                or width > MAX_IMAGE_WIDTH
                or height > MAX_IMAGE_HEIGHT
                or width * height > MAX_IMAGE_PIXEL_COUNT
            ):
                raise VisionInputValidationError(
                    status_code=413,
                    detail="Image dimensions exceed the maximum allowed limits.",
                )

            if getattr(uploaded_image, "n_frames", 1) != 1:
                raise VisionInputValidationError(
                    status_code=415,
                    detail="Animated images are not supported.",
                )

            uploaded_image.verify()

        # verify() checks structure; load() forces a complete pixel decode.
        with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
            uploaded_image.load()
    except VisionInputValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise VisionInputValidationError(
            status_code=413,
            detail="Image exceeds safe decompression limits.",
        ) from exc
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise VisionInputValidationError(
            status_code=400,
            detail="Uploaded file is not a valid image.",
        ) from exc
