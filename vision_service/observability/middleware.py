import logging
import re
import time
import uuid

from vision_service.observability.logging import request_id_context


logger = logging.getLogger(__name__)

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,128}\Z", re.ASCII)
_REQUEST_ID_HEADER = b"x-request-id"


def _request_id_from_scope(scope: dict) -> str:
    raw_value = None
    for name, value in scope.get("headers", []):
        if name.lower() == _REQUEST_ID_HEADER:
            raw_value = value
            break

    try:
        candidate = raw_value.decode("ascii") if raw_value is not None else ""
    except UnicodeDecodeError:
        candidate = ""

    if _REQUEST_ID_PATTERN.fullmatch(candidate):
        return candidate
    return uuid.uuid4().hex


class RequestObservabilityMiddleware:
    """Propagate request correlation and log HTTP status and elapsed time."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _request_id_from_scope(scope)
        scope.setdefault("state", {})["request_id"] = request_id

        context_token = request_id_context.set(request_id)
        started_at = time.perf_counter()
        status_code = 500
        escaped_exception_type = None

        async def send_with_request_id(message):
            nonlocal status_code

            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != _REQUEST_ID_HEADER
                ]
                headers.append((_REQUEST_ID_HEADER, request_id.encode("ascii")))
                message = {**message, "headers": headers}

            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception as exc:
            escaped_exception_type = type(exc).__name__
            raise
        finally:
            duration_ms = round(
                (time.perf_counter() - started_at) * 1000,
                2,
            )
            failed = escaped_exception_type is not None or status_code >= 500
            rejected = 400 <= status_code < 500

            extra = {
                "event": (
                    "http_request_failed"
                    if failed
                    else "http_request_rejected"
                    if rejected
                    else "http_request_completed"
                ),
                "request_id": request_id,
                "method": scope.get("method", "UNKNOWN"),
                "path": scope.get("path", ""),
                "status_code": status_code,
                "duration_ms": duration_ms,
            }
            if escaped_exception_type is not None:
                extra["exception_type"] = escaped_exception_type
                extra["category"] = "unhandled_application_error"
            elif failed:
                extra["category"] = "server_error"
            elif rejected:
                extra["category"] = "request_rejected"

            try:
                if failed:
                    logger.error("HTTP request failed", extra=extra)
                elif rejected:
                    logger.warning("HTTP request rejected", extra=extra)
                else:
                    logger.info("HTTP request completed", extra=extra)
            finally:
                request_id_context.reset(context_token)
