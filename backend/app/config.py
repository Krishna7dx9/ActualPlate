import os
from urllib.parse import urlsplit


def get_cors_allowed_origins() -> list[str]:
    """Load and normalize allowed browser origins from the environment."""
    configured_origins = os.getenv("BACKEND_CORS_ORIGINS", "")
    allowed_origins = []

    for value in configured_origins.split(","):
        value = value.strip()
        if not value:
            continue

        if value == "*":
            raise ValueError("BACKEND_CORS_ORIGINS does not allow wildcard origins.")

        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError as exc:
            raise ValueError(
                "BACKEND_CORS_ORIGINS must contain valid HTTP(S) origins."
            ) from exc

        if (
            any(character.isspace() for character in value)
            or parsed.scheme.lower() not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "BACKEND_CORS_ORIGINS must contain HTTP(S) origins "
                "without credentials, paths, query strings, or fragments."
            )

        scheme = parsed.scheme.lower()
        hostname = parsed.hostname.lower()
        if ":" in hostname:
            hostname = f"[{hostname}]"

        default_port = 80 if scheme == "http" else 443
        authority = hostname
        if port is not None and port != default_port:
            authority = f"{authority}:{port}"

        origin = f"{scheme}://{authority}"
        if origin not in allowed_origins:
            allowed_origins.append(origin)

    return allowed_origins
