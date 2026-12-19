import ipaddress
import os
import re
from urllib.parse import urlsplit

from dotenv import load_dotenv


# Load local development settings before application modules read credentials.
# Existing process environment variables take precedence over values in .env.
load_dotenv()


_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")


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

    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or parsed.netloc.endswith(":")
    ):
        raise ValueError("Origin must not contain credentials, paths, or invalid components.")

    hostname = parsed.hostname.lower()
    if hostname == "*" or "%" in hostname:
        raise ValueError("Wildcard and percent-encoded hostnames are not allowed.")

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            hostname = hostname.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise ValueError("Origin contains an invalid hostname.") from exc

        hostname = hostname.lower()
        dns_name = hostname[:-1] if hostname.endswith(".") else hostname
        labels = dns_name.split(".")
        if (
            not dns_name
            or len(hostname) > 254
            or any(not _HOST_LABEL.fullmatch(label) for label in labels)
            or (len(labels) > 1 and all(label.isdigit() for label in labels))
        ):
            raise ValueError("Origin contains an invalid hostname.")
        normalized_hostname = hostname
    else:
        normalized_hostname = address.compressed.lower()
        if address.version == 6:
            normalized_hostname = f"[{normalized_hostname}]"

    scheme = parsed.scheme.lower()
    default_port = 80 if scheme == "http" else 443
    authority = normalized_hostname
    if port is not None and port != default_port:
        authority = f"{authority}:{port}"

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
