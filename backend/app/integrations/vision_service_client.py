import base64
import binascii
import json
import logging
import math
import os
import re
import struct

import cv2
import numpy as np
import requests

from backend.app.config import get_vision_service_timeouts
from backend.app.modules.food_analysis.contracts import (
    is_positive_finite_number,
    normalize_food_label,
)


logger = logging.getLogger(__name__)
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class VisionServiceError(RuntimeError):
    """Raised when the Vision Service cannot complete an inference request."""


_MAX_CONTRACT_IMAGE_WIDTH = 8192
_MAX_CONTRACT_IMAGE_HEIGHT = 8192
_MAX_CONTRACT_IMAGE_PIXELS = 20_000_000


def _is_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _decode_png_payload(
    payload: object,
    field_name: str,
    *,
    expected_shape: tuple[int, int],
    channels: int,
) -> np.ndarray:
    if not isinstance(payload, str) or not payload:
        raise ValueError(f"{field_name} is missing.")

    try:
        decoded_bytes = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error, UnicodeEncodeError) as exc:
        raise ValueError(f"{field_name} is not valid Base64.") from exc

    if len(decoded_bytes) < 24 or not decoded_bytes.startswith(_PNG_SIGNATURE):
        raise ValueError(f"{field_name} must be a bare PNG payload.")
    if decoded_bytes[12:16] != b"IHDR":
        raise ValueError(f"{field_name} has no valid PNG IHDR chunk.")

    png_width, png_height = struct.unpack(">II", decoded_bytes[16:24])
    expected_height, expected_width = expected_shape
    if (
        png_width != expected_width
        or png_height != expected_height
        or png_width > _MAX_CONTRACT_IMAGE_WIDTH
        or png_height > _MAX_CONTRACT_IMAGE_HEIGHT
    ):
        raise ValueError(f"{field_name} dimensions do not match source dimensions.")

    try:
        decoded = cv2.imdecode(
            np.frombuffer(decoded_bytes, dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
    except cv2.error as exc:
        raise ValueError(f"{field_name} contains an invalid PNG.") from exc

    if (
        decoded is None
        or decoded.dtype != np.uint8
        or decoded.ndim != (2 if channels == 1 else 3)
        or (channels == 3 and decoded.shape[2] != 3)
        or decoded.size == 0
        or decoded.shape[:2] != expected_shape
    ):
        raise ValueError(f"{field_name} has invalid dimensions or pixel format.")
    return decoded


def _validate_depth_statistics(value: object) -> None:
    if not isinstance(value, dict) or set(value) != {"min", "median", "max"}:
        raise ValueError("food depth_m must contain min, median and max.")

    values = [value["min"], value["median"], value["max"]]
    if all(item is None for item in values):
        return
    if not all(is_positive_finite_number(item) for item in values):
        raise ValueError("food depth_m must be all null or positive finite meters.")
    if not float(values[0]) <= float(values[1]) <= float(values[2]):
        raise ValueError("food depth_m statistics are not ordered.")


def _validate_food_record(
    food: object,
    *,
    image_width: int,
    image_height: int,
    validate_mask_payloads: bool,
) -> None:
    if not isinstance(food, dict):
        raise ValueError("food record must be an object.")

    required = {
        "label",
        "score",
        "mask_pixels",
        "depth_m",
        "bbox",
        "mask_b64",
        "volume_cm3",
        "volume_status",
    }
    optional = {"scale_factor_applied", "volume_error"}
    if not required.issubset(food) or set(food) - required - optional:
        raise ValueError("food record fields do not match the /detect contract.")

    label = food["label"]
    if normalize_food_label(label) is None or label != label.strip():
        raise ValueError("food record label is invalid.")

    if not _is_finite_number(food["score"]) or not 0.0 <= float(food["score"]) <= 1.0:
        raise ValueError("food record score is invalid.")

    mask_pixels = food["mask_pixels"]
    if (
        not isinstance(mask_pixels, int)
        or isinstance(mask_pixels, bool)
        or not 1 <= mask_pixels <= image_width * image_height
    ):
        raise ValueError("food record mask_pixels is invalid.")

    _validate_depth_statistics(food["depth_m"])

    bbox = food["bbox"]
    if bbox is not None:
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(_is_finite_number(value) for value in bbox)
        ):
            raise ValueError("food record bbox is invalid.")
        x1, y1, x2, y2 = (float(value) for value in bbox)
        if not (
            0 <= x1 < x2 <= image_width
            and 0 <= y1 < y2 <= image_height
        ):
            raise ValueError("food record bbox is outside source dimensions.")

    status = food["volume_status"]
    volume = food["volume_cm3"]
    if status == "valid":
        if (
            not is_positive_finite_number(volume)
            or "volume_error" in food
            or not is_positive_finite_number(food.get("scale_factor_applied"))
        ):
            raise ValueError("valid food volume fields are inconsistent.")
    elif status == "unreliable":
        if (
            volume is not None
            or "scale_factor_applied" in food
            or not isinstance(food.get("volume_error"), str)
            or not food["volume_error"].strip()
        ):
            raise ValueError("unreliable food volume fields are inconsistent.")
    else:
        raise ValueError("food volume_status is invalid.")

    mask_b64 = food["mask_b64"]
    if validate_mask_payloads:
        mask = _decode_png_payload(
            mask_b64,
            "foods[].mask_b64",
            expected_shape=(image_height, image_width),
            channels=1,
        )
        if (
            not np.isin(mask, (0, 255)).all()
            or not np.any(mask)
            or int(np.count_nonzero(mask)) != mask_pixels
        ):
            raise ValueError("food mask must be binary and match mask_pixels.")
    elif mask_b64 is not None and not isinstance(mask_b64, str):
        raise ValueError("food record mask_b64 must be a string or null for preview-only processing.")


def _validate_detect_response(
    payload: dict,
    *,
    validate_mask_payloads: bool = True,
) -> None:
    """Validate the complete normal Backend-to-Vision-Service response."""
    required = {
        "foods",
        "image_width",
        "image_height",
        "depth_unit",
        "request_id",
        "depth_b64",
    }
    if set(payload) != required:
        raise ValueError("/detect response fields do not match the normal contract.")

    image_width = payload["image_width"]
    image_height = payload["image_height"]
    if (
        not isinstance(image_width, int)
        or isinstance(image_width, bool)
        or image_width <= 0
        or not isinstance(image_height, int)
        or isinstance(image_height, bool)
        or image_height <= 0
        or image_width > _MAX_CONTRACT_IMAGE_WIDTH
        or image_height > _MAX_CONTRACT_IMAGE_HEIGHT
        or image_width * image_height > _MAX_CONTRACT_IMAGE_PIXELS
    ):
        raise ValueError("/detect image dimensions are invalid.")

    if payload["depth_unit"] != "meters":
        raise ValueError("/detect depth_unit must be meters.")

    request_id = payload["request_id"]
    if (
        not isinstance(request_id, str)
        or re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", request_id) is None
    ):
        raise ValueError("/detect request_id is invalid.")

    foods = payload["foods"]
    if not isinstance(foods, list):
        raise ValueError("/detect foods must be a list.")

    for food in foods:
        _validate_food_record(
            food,
            image_width=image_width,
            image_height=image_height,
            validate_mask_payloads=validate_mask_payloads,
        )

    depth_preview = payload["depth_b64"]
    if depth_preview is None:
        if foods:
            raise ValueError("/detect depth_b64 is required when foods are present.")
    else:
        _decode_png_payload(
            depth_preview,
            "depth_b64",
            expected_shape=(image_height, image_width),
            channels=3,
        )



def _validate_error_response(payload: object) -> None:
    """Validate the fixed error body returned by FastAPI on non-2xx responses."""
    if (
        not isinstance(payload, dict)
        or set(payload) != {"detail"}
        or not isinstance(payload["detail"], str)
        or not payload["detail"].strip()
    ):
        raise ValueError("Vision Service error response must contain a non-empty detail.")


class VisionServiceClient:
    def __init__(self):
        self.endpoint = os.getenv("VISION_INFERENCE_ENDPOINT", "").rstrip("/")
        self.api_token = os.getenv("VISION_API_TOKEN", "").strip()

        if not self.api_token:
            raise ValueError(
                "Required environment variable VISION_API_TOKEN is not configured "
                "for the Backend-to-Vision-Service connection."
            )

        self.timeout = get_vision_service_timeouts()

    def detect(
        self,
        image_bytes: bytes,
        labels: list[str],
        media_type: str,
        scale_map: dict | None = None,
        *,
        validate_mask_payloads: bool = True,
    ) -> dict:
        """Send the original image bytes to the Vision Service as multipart data."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty.")

        if not self.endpoint:
            raise VisionServiceError("Vision Service endpoint is not configured.")

        data = {
            "labels": ",".join(labels),
        }

        if scale_map is not None:
            data["scale_map"] = json.dumps(scale_map)

        try:
            response = requests.post(
                f"{self.endpoint}/detect",
                files={
                    "file": ("upload", image_bytes, media_type),
                },
                data=data,
                headers={"x-api-token": self.api_token},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout as exc:
            logger.exception(
                "Vision Service request timed out",
                extra={"event": "vision_service_timeout"},
            )
            raise VisionServiceError(
                "Vision Service request timed out."
            ) from exc
        except requests.HTTPError as exc:
            status_code = (
                exc.response.status_code
                if exc.response is not None
                else None
            )
            try:
                if exc.response is None:
                    raise ValueError("Vision Service error response is missing.")
                _validate_error_response(exc.response.json())
            except (ValueError, TypeError, AttributeError):
                logger.warning(
                    "Vision Service error response did not match the declared error contract",
                    extra={
                        "event": "vision_service_error_contract_invalid",
                        "http_status": status_code,
                    },
                )
            logger.warning(
                "Vision Service returned an unsuccessful HTTP status",
                extra={
                    "event": "vision_service_http_error",
                    "http_status": status_code,
                },
            )
            raise VisionServiceError(
                "Vision Service returned an unsuccessful response."
            ) from exc
        except (requests.RequestException, ValueError) as exc:
            logger.exception(
                "Vision Service request failed",
                extra={"event": "vision_service_request_failed"},
            )
            raise VisionServiceError(
                "Unable to complete the Vision Service request."
            ) from exc

        if not isinstance(payload, dict):
            logger.error(
                "Vision Service returned a non-object response payload",
                extra={"event": "vision_service_invalid_response"},
            )
            raise VisionServiceError(
                "Vision Service returned an invalid response."
            )

        try:
            _validate_detect_response(
                payload,
                validate_mask_payloads=validate_mask_payloads,
            )
        except ValueError as exc:
            logger.error(
                "Vision Service returned invalid food records",
                extra={"event": "vision_service_invalid_response"},
            )
            raise VisionServiceError(
                "Vision Service returned an invalid response."
            ) from exc

        return payload
