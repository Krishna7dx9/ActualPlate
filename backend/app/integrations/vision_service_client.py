import base64
import json
import logging
import os

import requests

from backend.app.config import get_vision_service_timeouts
from backend.app.modules.food_analysis.contracts import (
    is_positive_finite_number,
    normalize_food_label,
)


logger = logging.getLogger(__name__)


class VisionServiceError(RuntimeError):
    """Raised when the Vision Service cannot complete an inference request."""


def _validate_foods_response(
    foods: object,
    *,
    validate_mask_payloads: bool = True,
) -> None:
    """Validate worker food records and optionally enforce encoded mask payloads."""
    if not isinstance(foods, list):
        raise ValueError("foods must be a list.")

    for food in foods:
        if not isinstance(food, dict):
            raise ValueError("food record must be an object.")

        if normalize_food_label(food.get("label")) is None:
            raise ValueError("food record label is invalid.")

        if validate_mask_payloads:
            mask_b64 = food.get("mask_b64")
            if not isinstance(mask_b64, str) or not mask_b64:
                raise ValueError("food record mask is missing.")

            try:
                decoded_mask = base64.b64decode(mask_b64, validate=True)
            except ValueError as exc:
                raise ValueError("food record mask is invalid.") from exc

            if not decoded_mask:
                raise ValueError("food record mask is empty.")

        volume_status = food.get("volume_status")
        volume = food.get("volume_cm3")

        if volume_status == "valid":
            if not is_positive_finite_number(volume):
                raise ValueError("valid food volume must be positive and finite.")
        elif volume_status == "unreliable":
            if volume is not None:
                raise ValueError("unreliable food volume must be null.")
        else:
            raise ValueError("food volume status is invalid.")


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
        debug: bool = False,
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
            "debug": "true" if debug else "false",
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
            _validate_foods_response(
                payload.get("foods"),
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
