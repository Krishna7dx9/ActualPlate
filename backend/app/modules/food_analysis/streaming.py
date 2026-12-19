import base64
import json
import logging

import cv2
import numpy as np
from starlette.concurrency import run_in_threadpool

from backend.app.integrations.vision_service_client import VisionServiceError
from backend.app.modules.food_analysis import service
from backend.app.modules.food_analysis.providers.food_recognition import (
    FoodRecognitionError,
)
from backend.app.modules.food_analysis.types import ValidatedImage


logger = logging.getLogger(__name__)

_PREVIEW_COLORS = (
    (0, 255, 0),
    (0, 165, 255),
    (255, 0, 0),
    (255, 255, 0),
)


def _event(step: str, status: str, message: str, **data) -> str:
    payload = {
        "step": step,
        "status": status,
        "message": message,
        **data,
    }
    return f"data: {json.dumps(payload)}\n\n"


def _encode_jpeg(image: np.ndarray) -> str:
    encoded, buffer = cv2.imencode(".jpg", image)
    if not encoded or not isinstance(buffer, np.ndarray) or buffer.size == 0:
        raise ValueError("Unable to encode image preview.")

    return base64.b64encode(buffer).decode("utf-8")


def _decode_preview_mask(mask_b64: object) -> np.ndarray | None:
    """Decode a preview mask, returning None for invalid or unavailable masks."""
    if mask_b64 is None:
        return None

    if not isinstance(mask_b64, str):
        logger.warning(
            "Skipping preview mask with an invalid payload type",
            extra={"event": "stream_preview_mask_invalid"},
        )
        return None

    if not mask_b64:
        return None

    try:
        mask_bytes = base64.b64decode(mask_b64, validate=True)
    except ValueError:
        logger.warning(
            "Skipping preview mask with invalid Base64",
            extra={"event": "stream_preview_mask_invalid_base64"},
        )
        return None

    if not mask_bytes:
        logger.warning(
            "Skipping empty preview mask",
            extra={"event": "stream_preview_mask_empty"},
        )
        return None

    try:
        mask = cv2.imdecode(
            np.frombuffer(mask_bytes, dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
    except cv2.error:
        logger.warning(
            "Skipping preview mask that OpenCV could not decode",
            extra={"event": "stream_preview_mask_decode_failed"},
        )
        return None

    if mask is None or mask.ndim != 2 or mask.size == 0:
        logger.warning(
            "Skipping preview mask that did not decode to a valid image",
            extra={"event": "stream_preview_mask_decode_failed"},
        )
        return None

    return mask


def _build_previews(image_bytes: bytes, foods_data: list[dict]) -> tuple[str, str]:
    """Build annotated previews directly from bytes without filesystem I/O."""
    encoded_image = np.frombuffer(image_bytes, dtype=np.uint8)
    image_array = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    if image_array is None or image_array.size == 0:
        raise ValueError("Uploaded image could not be decoded for preview.")

    detection_preview = image_array.copy()
    segmentation_preview = image_array.copy()

    for index, item in enumerate(foods_data):
        color = _PREVIEW_COLORS[index % len(_PREVIEW_COLORS)]
        bbox = item.get("bbox")

        if bbox:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(detection_preview, (x1, y1), (x2, y2), color, 2)

        mask = _decode_preview_mask(item.get("mask_b64"))
        if mask is None:
            continue

        if mask.shape != image_array.shape[:2]:
            try:
                mask = cv2.resize(
                    mask,
                    (image_array.shape[1], image_array.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            except cv2.error:
                logger.warning(
                    "Skipping preview mask that could not be resized",
                    extra={"event": "stream_preview_mask_resize_failed"},
                )
                continue

        colored_mask = np.zeros_like(segmentation_preview)
        colored_mask[mask > 127] = color
        segmentation_preview = cv2.addWeighted(
            segmentation_preview,
            1.0,
            colored_mask,
            0.35,
            0,
        )

    return _encode_jpeg(detection_preview), _encode_jpeg(segmentation_preview)


async def process_image_stream(image: ValidatedImage):
    """Stream analysis progress while keeping blocking work off the event loop."""
    yield _event("gemma", "running", "Gemma is analyzing...")

    try:
        detected_foods = await run_in_threadpool(service.recognize_foods, image)
    except FoodRecognitionError:
        logger.exception(
            "Streaming food recognition failed",
            extra={"event": "stream_food_recognition_failed"},
        )
        yield _event(
            "gemma",
            "error",
            "Food recognition service is temporarily unavailable.",
        )
        return

    yield _event(
        "gemma",
        "done",
        "Gemma identified foods",
        data=detected_foods,
    )

    if not detected_foods:
        return

    yield _event("dino", "running", "Running DINO, SAM2, and 3D Math...")

    try:
        detections = await run_in_threadpool(
            service.detect_geometry,
            image.content,
            detected_foods,
            image.media_type,
            validate_mask_payloads=False,
        )
    except VisionServiceError:
        logger.exception(
            "Streaming vision analysis failed",
            extra={"event": "stream_vision_service_failed"},
        )
        yield _event(
            "dino",
            "error",
            "Vision analysis service is temporarily unavailable.",
        )
        return

    foods_data = detections.get("foods", [])

    try:
        detection_preview, segmentation_preview = await run_in_threadpool(
            _build_previews,
            image.content,
            foods_data,
        )
    except (ValueError, cv2.error):
        logger.exception(
            "Streaming image preview generation failed",
            extra={"event": "stream_preview_generation_failed"},
        )
        yield _event(
            "preview",
            "error",
            "Unable to generate image previews.",
        )
        return

    yield _event(
        "dino",
        "done",
        "DINO localized",
        image=detection_preview,
    )
    yield _event(
        "sam2",
        "done",
        "SAM2 segmented",
        image=segmentation_preview,
    )

    yield _event(
        "depth",
        "done",
        "Depth map generated",
        image=detections.get("depth_b64", ""),
    )
    yield _event("volume", "done", "Volume calculated")
    yield _event("nutrition", "running", "Fetching FatSecret...")

    nutrition_results = await run_in_threadpool(
        service.build_nutrition_results,
        detected_foods,
        foods_data,
    )
    final_payload = service.build_response(
        detected_foods,
        foods_data,
        nutrition_results,
        strip_masks=True,
    )

    yield _event(
        "nutrition",
        "done",
        "Complete",
        final=final_payload,
    )
