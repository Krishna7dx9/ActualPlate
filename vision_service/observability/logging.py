import json
import logging
import os
import re
from contextvars import ContextVar
from datetime import datetime, timezone


request_id_context: ContextVar[str | None] = ContextVar(
    "vision_request_id",
    default=None,
)

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,128}\Z", re.ASCII)
_SECRET_ASSIGNMENT_PATTERNS = (
    re.compile(
        r"(?i)(\b(?:api[_-]?token|access[_-]?token|token|authorization|api[_-]?key|client[_-]?secret|password|secret)\b\s*[:=]\s*)(?:bearer\s+)?([^\s,;]+)"
    ),
    re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]+"),
)


def _redact_message(message: str) -> str:
    """Remove credential-like values accidentally interpolated into messages."""
    redacted = message
    for pattern in _SECRET_ASSIGNMENT_PATTERNS:
        if pattern.groups == 2:
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
        else:
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
    return redacted


class SafeRecordFilter(logging.Filter):
    """Add request context and remove unapproved fields before log propagation."""

    _BUILTIN_FIELDS = frozenset(logging.makeLogRecord({}).__dict__)
    _SAFE_EXTRA_FIELDS = frozenset(
        {
            "event",
            "request_id",
            "method",
            "path",
            "status_code",
            "duration_ms",
            "duration_seconds",
            "category",
            "inference_stage",
            "model_name",
            "device",
            "exception_type",
        }
    )

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = "Log message formatting failed."
        record.msg = _redact_message(message)
        record.args = ()

        request_id = request_id_context.get()
        if request_id is not None:
            record.request_id = request_id
        elif not hasattr(record, "request_id"):
            record.request_id = None

        for field in tuple(record.__dict__):
            if (
                field not in self._BUILTIN_FIELDS
                and field not in self._SAFE_EXTRA_FIELDS
            ):
                delattr(record, field)

        # Avoid forwarding exception tracebacks or stack snapshots to
        # additional handlers such as Uvicorn's root logger.
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        return True


class JsonFormatter(logging.Formatter):
    """Format application events as one safe structured JSON object per line."""

    _SAFE_FIELDS = (
        "event",
        "method",
        "path",
        "status_code",
        "duration_ms",
        "duration_seconds",
        "category",
        "inference_stage",
        "model_name",
        "device",
        "exception_type",
    )

    def format(self, record: logging.LogRecord) -> str:
        try:
            message = record.getMessage()
        except Exception:
            message = "Log message formatting failed."

        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc,
            ).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": _redact_message(message),
        }

        request_id = getattr(record, "request_id", None)
        if (
            isinstance(request_id, str)
            and _REQUEST_ID_PATTERN.fullmatch(request_id)
        ):
            payload["request_id"] = request_id

        for field in self._SAFE_FIELDS:
            value = getattr(record, field, None)
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                payload[field] = (
                    _redact_message(value) if isinstance(value, str) else value
                )

        # Exception text and tracebacks are intentionally excluded. The event
        # records exception_type and a controlled category without serializing
        # arbitrary provider messages, filesystem paths or embedded secrets.
        return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def configure_logging() -> None:
    """Configure one structured handler for the Vision Service logger tree."""
    raw_level = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
    level = logging.getLevelName(raw_level)
    if not isinstance(level, int):
        raise ValueError("LOG_LEVEL must be a valid Python logging level.")

    application_logger = logging.getLogger("vision_service")
    application_logger.setLevel(level)
    application_logger.propagate = False

    if getattr(application_logger, "_actualplate_logging_configured", False):
        return

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    handler.addFilter(SafeRecordFilter())
    application_logger.addHandler(handler)
    application_logger._actualplate_logging_configured = True
