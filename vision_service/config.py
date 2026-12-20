import math
import os


def _positive_int_setting(name: str, default: int) -> int:
    """Read a positive integer setting and fail during startup if invalid."""
    raw_value = os.environ.get(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc

    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _threshold_setting(name: str, default: float) -> float:
    """Read a finite model confidence threshold in the inclusive [0, 1] range."""
    raw_value = os.environ.get(name, str(default))
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite number between 0 and 1.") from exc

    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0 and 1.")
    return value


VISION_API_TOKEN = os.environ.get("VISION_API_TOKEN", "").strip()
if not VISION_API_TOKEN:
    raise RuntimeError(
        "Required environment variable VISION_API_TOKEN is not configured."
    )

GROUNDING_DINO_MODEL_ID = os.environ.get(
    "GROUNDING_DINO_MODEL_ID",
    "IDEA-Research/grounding-dino-base",
)
SAM2_MODEL_ID = os.environ.get(
    "SAM2_MODEL_ID",
    "facebook/sam2-hiera-large",
)
MOGE_MODEL_ID = os.environ.get(
    "MOGE_MODEL_ID",
    "microsoft/moge-2-vitl-normal",
)

# "auto" selects CUDA when available and otherwise CPU. Explicit device
# requests fail clearly when the requested accelerator is unavailable.
VISION_DEVICE = os.environ.get("VISION_DEVICE", "auto")

BOX_THRESHOLD = _threshold_setting("BOX_THRESHOLD", 0.35)
TEXT_THRESHOLD = _threshold_setting("TEXT_THRESHOLD", 0.25)

# This is a per-process limit. Use one worker process per GPU unless the
# deployment has an explicitly tested multi-process GPU allocation policy.
VISION_MAX_CONCURRENT_INFERENCES = _positive_int_setting(
    "VISION_MAX_CONCURRENT_INFERENCES",
    1,
)

VISION_API_TITLE = "ActualPlate Vision API"
VISION_API_VERSION = "2.0.0"
MAX_ARRAY_SIDE = 512
MAX_FOOD_LABEL_LENGTH = 100

# The byte limit shares MAX_IMAGE_UPLOAD_MB with the Backend upload boundary.
MAX_IMAGE_UPLOAD_BYTES = (
    _positive_int_setting("MAX_IMAGE_UPLOAD_MB", 10) * 1024 * 1024
)
# The public response contract has fixed upper bounds so the Backend can
# validate payload dimensions before decoding returned PNG images. Deployments
# may lower these limits, but must not increase them without a coordinated
# Backend contract change.
MAX_IMAGE_WIDTH = _positive_int_setting("VISION_MAX_IMAGE_WIDTH", 8192)
MAX_IMAGE_HEIGHT = _positive_int_setting("VISION_MAX_IMAGE_HEIGHT", 8192)
MAX_IMAGE_PIXEL_COUNT = _positive_int_setting(
    "VISION_MAX_IMAGE_PIXELS",
    20_000_000,
)
if (
    MAX_IMAGE_WIDTH > 8192
    or MAX_IMAGE_HEIGHT > 8192
    or MAX_IMAGE_PIXEL_COUNT > 20_000_000
):
    raise ValueError(
        "Vision image limits cannot exceed the Backend response contract limits."
    )

SUPPORTED_MEDIA_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}
