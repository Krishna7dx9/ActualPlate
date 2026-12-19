import json
import logging
import os

import requests
from dotenv import load_dotenv

from backend.app.config import get_vision_service_timeouts


load_dotenv()

logger = logging.getLogger(__name__)


class VisionServiceError(RuntimeError):
    """Raised when the Vision Service cannot complete an inference request."""


class VisionServiceClient:
    def __init__(self):
        self.endpoint = os.getenv("VISION_INFERENCE_ENDPOINT", "").rstrip("/")
        self.api_token = os.getenv("VISION_API_TOKEN")
        self.timeout = get_vision_service_timeouts()

        if not self.api_token:
            raise ValueError(
                "VISION_API_TOKEN must be set for the backend to call the vision worker."
            )

    def detect(
        self,
        image_bytes: bytes,
        labels: list[str],
        media_type: str,
        scale_map: dict | None = None,
        debug: bool = False,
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

        if scale_map:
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
                "Vision Service returned an invalid response payload",
                extra={"event": "vision_service_invalid_response"},
            )
            raise VisionServiceError(
                "Vision Service returned an invalid response."
            )

        return payload
