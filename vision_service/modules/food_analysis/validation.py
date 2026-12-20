import io
import json
import warnings

from PIL import Image, UnidentifiedImageError

from vision_service.config import MAX_FOOD_LABEL_LENGTH, SUPPORTED_MEDIA_TYPES
from vision_service.modules.food_analysis.contracts import is_positive_finite_number
from vision_service.modules.food_analysis.types import ScaleMap


class VisionInputValidationError(ValueError):
    """Framework-independent validation failure with an HTTP mapping."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


def parse_food_labels(raw_labels: str) -> list[str]:
    """Parse the existing comma-delimited food-label request field."""
    labels = [label.strip() for label in raw_labels.split(",") if label.strip()]
    if not labels:
        raise VisionInputValidationError(status_code=400, detail="No labels provided.")
    if any(
        len(label) > MAX_FOOD_LABEL_LENGTH
        or not label.isprintable()
        or "," in label
        for label in labels
    ):
        raise VisionInputValidationError(status_code=400, detail="Food labels contain an invalid value.")
    return labels


def validate_scale_map(parsed_scale_map: object) -> ScaleMap:
    """Validate and normalize optional per-food physical measurements."""
    if not isinstance(parsed_scale_map, dict):
        raise VisionInputValidationError(status_code=400, detail="scale_map must be a JSON object.")

    validated: ScaleMap = {}
    for label, measurements in parsed_scale_map.items():
        normalized_label = label.strip() if isinstance(label, str) else ""
        if (
            not normalized_label
            or len(normalized_label) > MAX_FOOD_LABEL_LENGTH
            or not normalized_label.isprintable()
            or not isinstance(measurements, dict)
        ):
            raise VisionInputValidationError(
                status_code=400,
                detail="scale_map contains an invalid food entry.",
            )

        normalized: dict[str, float | None] = {}
        for key in ("diameter", "thickness"):
            value = measurements.get(key)
            if value is None:
                normalized[key] = None
            elif is_positive_finite_number(value):
                normalized[key] = float(value)
            else:
                raise VisionInputValidationError(
                    status_code=400,
                    detail=(
                        "scale_map measurements must be positive finite "
                        "numbers or null."
                    ),
                )
        validated[normalized_label.lower()] = normalized

    return validated


def parse_scale_map(raw_scale_map: str | None) -> ScaleMap:
    """Parse the optional JSON scale map without changing the API contract."""
    if not raw_scale_map:
        return {}
    try:
        parsed = json.loads(raw_scale_map)
    except json.JSONDecodeError as exc:
        raise VisionInputValidationError(
            status_code=400,
            detail="Invalid scale_map JSON format.",
        ) from exc
    return validate_scale_map(parsed)


def validate_uploaded_image(
    image_bytes: bytes,
    declared_media_type: str,
) -> None:
    """Validate image content independently of the Backend upload validator."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
                actual_media_type = SUPPORTED_MEDIA_TYPES.get(uploaded_image.format)
                if actual_media_type != declared_media_type:
                    raise VisionInputValidationError(
                        status_code=415,
                        detail="Image content does not match the declared media type.",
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
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise VisionInputValidationError(
            status_code=400,
            detail="Uploaded file is not a valid image.",
        ) from exc
