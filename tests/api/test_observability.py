import json
import logging
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.observability.logging import JsonFormatter


ALLOWED_ORIGIN = "https://frontend.example"


class RecordCaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def test_request_id_is_generated_and_exposed_to_browser():
    client = TestClient(create_app(cors_origins=[ALLOWED_ORIGIN]))

    response = client.get(
        "/openapi.json",
        headers={"Origin": ALLOWED_ORIGIN},
    )

    request_id = response.headers["x-request-id"]

    assert response.status_code == 200
    assert len(request_id) == 32
    assert all(character in "0123456789abcdef" for character in request_id)
    assert response.headers["access-control-expose-headers"] == "X-Request-ID"


def test_valid_incoming_request_id_is_preserved():
    request_id = "gateway-trace-123"
    client = TestClient(create_app(cors_origins=[ALLOWED_ORIGIN]))

    response = client.get(
        "/openapi.json",
        headers={"X-Request-ID": request_id},
    )

    assert response.headers["x-request-id"] == request_id


def test_invalid_incoming_request_id_is_replaced():
    invalid_request_id = "x" * 129
    client = TestClient(create_app(cors_origins=[ALLOWED_ORIGIN]))

    response = client.get(
        "/openapi.json",
        headers={"X-Request-ID": invalid_request_id},
    )

    assert response.headers["x-request-id"] != invalid_request_id
    assert len(response.headers["x-request-id"]) == 32


def test_cors_preflight_also_receives_a_request_id():
    client = TestClient(create_app(cors_origins=[ALLOWED_ORIGIN]))

    response = client.options(
        "/upload-image",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-request-id",
        },
    )

    assert response.status_code == 200
    assert response.headers["x-request-id"]
    assert len(response.headers["x-request-id"]) == 32
    assert "x-request-id" in response.headers["access-control-allow-headers"].lower()


def test_request_completion_log_contains_request_id_and_duration():
    capture_handler = RecordCaptureHandler()
    middleware_logger = logging.getLogger(
        "backend.app.observability.middleware"
    )
    middleware_logger.addHandler(capture_handler)

    try:
        client = TestClient(create_app(cors_origins=[ALLOWED_ORIGIN]))
        response = client.get("/openapi.json")
    finally:
        middleware_logger.removeHandler(capture_handler)

    request_logs = [
        record
        for record in capture_handler.records
        if getattr(record, "event", None) == "http_request_completed"
    ]

    assert response.status_code == 200
    assert len(request_logs) == 1
    assert request_logs[0].request_id == response.headers["x-request-id"]
    assert request_logs[0].method == "GET"
    assert request_logs[0].path == "/openapi.json"
    assert request_logs[0].status_code == 200
    assert request_logs[0].duration_ms >= 0


def test_json_formatter_emits_structured_request_fields():
    record = logging.LogRecord(
        name="backend.app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="HTTP request completed",
        args=(),
        exc_info=None,
    )
    record.request_id = "trace-123"
    record.event = "http_request_completed"
    record.method = "GET"
    record.path = "/health/live"
    record.status_code = 200
    record.duration_ms = 12.5

    payload = json.loads(JsonFormatter().format(record))

    assert payload["level"] == "INFO"
    assert payload["message"] == "HTTP request completed"
    assert payload["request_id"] == "trace-123"
    assert payload["event"] == "http_request_completed"
    assert payload["method"] == "GET"
    assert payload["path"] == "/health/live"
    assert payload["status_code"] == 200
    assert payload["duration_ms"] == 12.5


def test_unhandled_exception_returns_safe_error_response_and_logs_failure(valid_image_bytes):
    capture_handler = RecordCaptureHandler()
    middleware_logger = logging.getLogger(
        "backend.app.observability.middleware"
    )
    middleware_logger.addHandler(capture_handler)

    try:
        client = TestClient(
            create_app(cors_origins=[ALLOWED_ORIGIN]),
            raise_server_exceptions=False,
        )

        with patch(
            "backend.app.modules.food_analysis.service.process_image",
            side_effect=RuntimeError("internal database connection details"),
        ):
            response = client.post(
                "/upload-image",
                files={"file": ("image.jpg", valid_image_bytes, "image/jpeg")},
                headers={"Origin": ALLOWED_ORIGIN},
            )
    finally:
        middleware_logger.removeHandler(capture_handler)

    failure_logs = [
        record
        for record in capture_handler.records
        if getattr(record, "event", None) == "http_request_failed"
    ]

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal Server Error"}
    assert "internal database connection details" not in response.text
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert response.headers["x-request-id"]
    assert len(failure_logs) == 1
    assert failure_logs[0].request_id == response.headers["x-request-id"]
    assert failure_logs[0].status_code == 500
