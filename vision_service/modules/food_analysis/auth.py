import secrets

from vision_service.config import VISION_API_TOKEN


class VisionAuthenticationError(Exception):
    """Raised when a request does not provide the configured service token."""


def check_auth(provided_token: str | None) -> None:
    """Require the configured service token using constant-time comparison."""
    if provided_token is None or not provided_token.strip():
        raise VisionAuthenticationError("Missing API token.")

    candidate = provided_token.strip()
    if not secrets.compare_digest(
        candidate.encode("utf-8"),
        VISION_API_TOKEN.encode("utf-8"),
    ):
        raise VisionAuthenticationError("Invalid API token.")
