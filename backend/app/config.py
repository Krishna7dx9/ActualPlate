import ipaddress
import math
import os
from urllib.parse import urlsplit

from dotenv import load_dotenv


# Load local development settings before application modules read credentials.
# Existing process environment variables take precedence over values in .env.
load_dotenv()


def get_max_image_upload_bytes() -> int:
    """Return the configured maximum image upload size in bytes."""
    raw_value = os.getenv("MAX_IMAGE_UPLOAD_MB", "10")

    try:
        max_upload_mb = int(raw_value)
    except ValueError as exc:
        raise ValueError("MAX_IMAGE_UPLOAD_MB must be a positive integer.") from exc

    if max_upload_mb <= 0:
        raise ValueError("MAX_IMAGE_UPLOAD_MB must be a positive integer.")

    return max_upload_mb * 1024 * 1024



def get_vision_service_timeouts() -> tuple[float, float]:
    """Return positive connection and response timeouts for Vision Service."""
    timeout_settings = (
        ("VISION_SERVICE_CONNECT_TIMEOUT_SECONDS", "5"),
        ("VISION_SERVICE_READ_TIMEOUT_SECONDS", "300"),
    )
    timeouts = []

    for setting, default in timeout_settings:
        raw_value = os.getenv(setting, default)

        try:
            timeout = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"{setting} must be a positive finite number.") from exc

        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"{setting} must be a positive finite number.")

        timeouts.append(timeout)

    return timeouts[0], timeouts[1]


def _normalize_origin(value: str) -> str:
    """Validate and normalize one HTTP(S) origin."""
    if any(character.isspace() for character in value) or any(
        delimiter in value for delimiter in ("?", "#", "\\")
    ):
        raise ValueError("Origin contains whitespace or an invalid URL delimiter.")

    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Origin must be a valid HTTP(S) origin.") from exc

    hostname = parsed.hostname
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or parsed.netloc.endswith(":")
    ):
        raise ValueError("Origin must not contain credentials, paths, or invalid components.")

    if hostname == "*" or "%" in hostname:
        raise ValueError("Wildcard and percent-encoded hostnames are not allowed.")

    if ":" in hostname:
        try:
            hostname = f"[{ipaddress.IPv6Address(hostname).compressed}]"
        except ValueError as exc:
            raise ValueError("Origin contains an invalid IPv6 address.") from exc
    else:
        try:
            hostname = hostname.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise ValueError("Origin contains an invalid hostname.") from exc

    scheme = parsed.scheme.lower()
    default_port = 80 if scheme == "http" else 443
    authority = hostname if port is None or port == default_port else f"{hostname}:{port}"

    return f"{scheme}://{authority}"


def get_cors_allowed_origins() -> list[str]:
    """Load and normalize the explicitly configured browser origins."""
    configured_origins = os.getenv("BACKEND_CORS_ORIGINS", "")
    allowed_origins = []

    for value in configured_origins.split(","):
        value = value.strip()
        if not value:
            continue

        if value == "*":
            raise ValueError("BACKEND_CORS_ORIGINS does not allow wildcard origins.")

        origin = _normalize_origin(value)
        if origin not in allowed_origins:
            allowed_origins.append(origin)

    return allowed_origins
