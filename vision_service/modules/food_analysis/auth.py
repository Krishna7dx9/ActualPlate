from fastapi import HTTPException

from vision_service.config import VISION_API_TOKEN


if not VISION_API_TOKEN:
    raise ValueError("VISION_API_TOKEN environment variable must be set.")


def check_auth(provided_token: str | None) -> None:
    """Require the configured service token for inference requests."""
    if provided_token != VISION_API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid API token.")
