import os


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
    "Ruicheng/moge-2-vitl-normal",
)

# "auto" selects CUDA when available and otherwise CPU. Explicit device
# requests fail clearly when the requested accelerator is unavailable.
VISION_DEVICE = os.environ.get("VISION_DEVICE", "auto")

SHOW_VISUALIZATIONS = os.environ.get(
    "SHOW_VISUALIZATIONS",
    "false",
).lower() == "true"

BOX_THRESHOLD = float(os.environ.get("BOX_THRESHOLD", "0.35"))
TEXT_THRESHOLD = float(os.environ.get("TEXT_THRESHOLD", "0.25"))

VISION_API_TITLE = "ActualPlate Vision API"
VISION_API_VERSION = "1.0.0"
MAX_ARRAY_SIDE = 512
MAX_FOOD_LABEL_LENGTH = 100
SUPPORTED_MEDIA_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}
