import logging
import re
import time
import uuid

from backend.app.observability.logging import request_id_context


logger = logging.getLogger(__name__)

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,128}\Z", re.ASCII)
_REQUEST_ID_HEADER = b"x-request-id"


class RequestObservabilityMiddleware:
    """Add request correlation and completion timing to HTTP requests."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_headers = {
            name.lower(): value
            for name, value in scope.get("headers", [])
        }
        raw_request_id = request_headers.get(_REQUEST_ID_HEADER)

        try:
            candidate = raw_request_id.decode("ascii") if raw_request_id else ""
        except UnicodeDecodeError:
            candidate = ""

        request_id = (
            candidate
            if _REQUEST_ID_PATTERN.fullmatch(candidate)
            else uuid.uuid4().hex
        )

        scope.setdefault("state", {})["request_id"] = request_id
        context_token = request_id_context.set(request_id)
        started_at = time.perf_counter()
        status_code = 500

        async def send_with_request_id(message):
            nonlocal status_code

            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != _REQUEST_ID_HEADER
                ]
                response_headers.append(
                    (_REQUEST_ID_HEADER, request_id.encode("ascii"))
                )
                message = {**message, "headers": response_headers}

            await send(message)

        request_failed = False

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            request_failed = True
            raise
        finally:
            duration_ms = round(
                (time.perf_counter() - started_at) * 1000,
                2,
            )

            try:
                log_method = logger.warning if request_failed else logger.info
                log_method(
                    "HTTP request failed" if request_failed else "HTTP request completed",
                    extra={
                        "event": "http_request_failed" if request_failed else "http_request_completed",
                        "method": scope.get("method", "UNKNOWN"),
                        "path": scope.get("path", ""),
                        "status_code": status_code,
                        "duration_ms": duration_ms,
                        "request_id": request_id,
                    },
                )
            finally:
                request_id_context.reset(context_token)
