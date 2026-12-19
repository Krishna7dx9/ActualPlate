import json
import logging
import os

import requests

from dotenv import load_dotenv


load_dotenv()

logger = logging.getLogger(__name__)

VISION_INFERENCE_ENDPOINT = os.getenv("VISION_INFERENCE_ENDPOINT", "")


class VisionServiceClient:

    def __init__(self):
        self.endpoint = f"{VISION_INFERENCE_ENDPOINT}/detect"
        self.api_token = os.environ.get("VISION_API_TOKEN")

        if not self.api_token:
            raise ValueError(
                "VISION_API_TOKEN must be set for the backend to call the vision worker."
            )

        logger.info(
            "Vision service client created",
            extra={"event": "vision_service_client_created"},
        )

    def detect(
        self,
        image_path: str,
        labels: list[str],
        media_type: str,
        scale_map: dict | None = None,
        debug: bool = False,
    ):
        data = {
            "labels": ",".join(labels),
            "debug": "true" if debug else "false",
        }

        if scale_map:
            data["scale_map"] = json.dumps(scale_map)

        headers = {
            "x-api-token": self.api_token,
        }

        with open(image_path, "rb") as image:
            response = requests.post(
                self.endpoint,
                files={
                    "file": (
                        os.path.basename(image_path),
                        image,
                        media_type,
                    )
                },
                data=data,
                headers=headers,
                timeout=300,
            )

        response.raise_for_status()
        return response.json()
