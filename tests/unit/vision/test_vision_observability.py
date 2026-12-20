import json
import logging
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from io import BytesIO

from vision_service.main import app
from vision_service.modules.food_analysis.inference import models, pipeline
from vision_service.observability.logging import JsonFormatter


client = TestClient(app)


class CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _capture(logger_name: str):
    logger = logging.getLogger(logger_name)
    handler = CaptureHandler()
    logger.addHandler(handler)
    return logger, handler


def _meal_image_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (16, 16), color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_request_id_is_generated_for_every_http_request():
    response = client.get("/health/live")

    request_id = response.headers["x-request-id"]
    assert response.status_code == 200
    assert len(request_id) == 32
    assert all(character in "0123456789abcdef" for character in request_id)


def test_valid_request_id_is_propagated_to_response_and_detect_payload():
    request_id = "gateway-trace-123"

    async def fake_analyze_food_image(**kwargs):
        return {
            "foods": [],
            "request_id": kwargs["request_id"],
        }

    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
        side_effect=fake_analyze_food_image,
    ):
        response = client.post(
            "/detect",
            files={"file": ("meal.png", _meal_image_bytes(), "image/png")},
            data={"labels": "rice"},
            headers={
                "x-api-token": "test-token",
                "x-request-id": request_id,
            },
        )

    assert response.status_code == 200
    assert response.headers["x-request-id"] == request_id
    assert response.json()["request_id"] == request_id


@pytest.mark.parametrize(
    "invalid_request_id",
    [
        "x" * 129,
        "bad request id",
        "trace/with/slash",
    ],
)
def test_invalid_request_id_is_replaced(invalid_request_id):
    response = client.get(
        "/health/live",
        headers={"x-request-id": invalid_request_id},
    )

    generated = response.headers["x-request-id"]
    assert generated != invalid_request_id
    assert len(generated) == 32
    assert all(character in "0123456789abcdef" for character in generated)


def test_request_completion_log_has_request_id_status_and_duration():
    logger, handler = _capture("vision_service.observability.middleware")
    try:
        response = client.get("/health/live")
    finally:
        logger.removeHandler(handler)

    records = [
        record for record in handler.records
        if getattr(record, "event", None) == "http_request_completed"
    ]

    assert response.status_code == 200
    assert len(records) == 1
    record = records[0]
    assert record.request_id == response.headers["x-request-id"]
    assert record.method == "GET"
    assert record.path == "/health/live"
    assert record.status_code == 200
    assert record.duration_ms >= 0


def test_json_formatter_emits_structured_fields_and_redacts_secrets():
    record = logging.LogRecord(
        name="vision_service.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="Authentication rejected api_token=super-secret-value",
        args=(),
        exc_info=None,
    )
    record.request_id = "trace-123"
    record.event = "vision_request_rejected"
    record.category = "authentication"
    record.status_code = 401
    record.api_token = "another-secret"
    record.image_bytes = b"private-image-bytes"

    payload = json.loads(JsonFormatter().format(record))

    assert payload["level"] == "WARNING"
    assert payload["event"] == "vision_request_rejected"
    assert payload["request_id"] == "trace-123"
    assert payload["category"] == "authentication"
    assert payload["status_code"] == 401
    assert "super-secret-value" not in json.dumps(payload)
    assert "another-secret" not in json.dumps(payload)
    assert "private-image-bytes" not in json.dumps(payload)
    assert "[REDACTED]" in payload["message"]
    assert "api_token" not in payload


def test_inference_stage_logs_start_completion_and_duration():
    logger, handler = _capture("vision_service.modules.food_analysis.inference.pipeline")
    try:
        result = pipeline._run_timed_stage(
            "depth_estimation",
            lambda: {"depth": "not-logged"},
        )
    finally:
        logger.removeHandler(handler)

    events = [
        record for record in handler.records
        if getattr(record, "inference_stage", None) == "depth_estimation"
    ]

    assert result == {"depth": "not-logged"}
    assert [record.event for record in events] == [
        "vision_inference_stage_started",
        "vision_inference_stage_completed",
    ]
    assert events[-1].duration_ms >= 0
    assert "not-logged" not in JsonFormatter().format(events[-1])


def test_failed_inference_stage_logs_controlled_error_without_exception_message():
    logger, handler = _capture("vision_service.modules.food_analysis.inference.pipeline")
    try:
        with pytest.raises(RuntimeError):
            pipeline._run_timed_stage(
                "segmentation",
                lambda: (_ for _ in ()).throw(
                    RuntimeError("private checkpoint path and secret")
                ),
            )
    finally:
        logger.removeHandler(handler)

    failed = [
        record for record in handler.records
        if getattr(record, "event", None) == "vision_inference_stage_failed"
    ]

    assert len(failed) == 1
    assert failed[0].inference_stage == "segmentation"
    assert failed[0].exception_type == "RuntimeError"
    assert failed[0].duration_ms >= 0
    assert failed[0].exc_info is None
    assert "private checkpoint path and secret" not in JsonFormatter().format(failed[0])


def test_model_loading_logs_started_success_and_elapsed_time():
    logger, handler = _capture("vision_service.modules.food_analysis.inference.models")
    try:
        result = models._load_component(
            "sam2",
            lambda: "loaded-model",
        )
    finally:
        logger.removeHandler(handler)

    events = [
        record for record in handler.records
        if getattr(record, "model_name", None) == "sam2"
    ]

    assert result == "loaded-model"
    assert [record.event for record in events] == [
        "vision_model_load_started",
        "vision_model_load_succeeded",
    ]
    assert events[-1].duration_seconds >= 0


def test_model_loading_failure_logs_category_and_exception_type_without_message():
    logger, handler = _capture("vision_service.modules.food_analysis.inference.models")
    try:
        with pytest.raises(RuntimeError):
            models._load_component(
                "moge",
                lambda: (_ for _ in ()).throw(
                    RuntimeError("private model cache path")
                ),
            )
    finally:
        logger.removeHandler(handler)

    failed = [
        record for record in handler.records
        if getattr(record, "event", None) == "vision_model_load_failed"
    ]

    assert len(failed) == 1
    assert failed[0].model_name == "moge"
    assert failed[0].exception_type == "RuntimeError"
    assert failed[0].duration_seconds >= 0
    assert failed[0].exc_info is None
    assert "private model cache path" not in JsonFormatter().format(failed[0])


def test_detect_returns_safe_error_and_logs_only_controlled_failure_fields():
    logger, handler = _capture("vision_service.modules.food_analysis.router")
    private_message = "token=top-secret /opt/private/model-cache"
    try:
        with patch(
            "vision_service.modules.food_analysis.router.service.analyze_food_image",
            new_callable=AsyncMock,
            side_effect=RuntimeError(private_message),
        ):
            response = client.post(
                "/detect",
                files={"file": ("meal.png", _meal_image_bytes(), "image/png")},
                data={"labels": "rice"},
                headers={"x-api-token": "test-token"},
            )
    finally:
        logger.removeHandler(handler)

    failures = [
        record for record in handler.records
        if getattr(record, "event", None) == "vision_processing_failed"
    ]

    assert response.status_code == 500
    assert response.json() == {"detail": "Vision inference could not be completed."}
    assert private_message not in response.text
    assert "/opt/private/model-cache" not in response.text
    assert "top-secret" not in response.text
    assert "test-token" not in response.text
    assert response.headers["x-request-id"]
    assert len(failures) == 1
    assert failures[0].category == "internal_error"
    assert failures[0].exception_type == "RuntimeError"
    assert failures[0].request_id == response.headers["x-request-id"]
    assert failures[0].exc_info is None
    assert private_message not in JsonFormatter().format(failures[0])


def test_validation_failure_logs_category_without_echoing_input():
    logger, handler = _capture("vision_service.modules.food_analysis.router")
    try:
        response = client.post(
            "/detect",
            files={"file": ("meal.png", _meal_image_bytes(), "image/png")},
            data={"labels": "   "},
            headers={"x-api-token": "test-token"},
        )
    finally:
        logger.removeHandler(handler)

    failures = [
        record for record in handler.records
        if getattr(record, "event", None) == "vision_request_rejected"
    ]

    assert response.status_code == 400
    assert response.json() == {
        "detail": "At least one food label must be provided."
    }
    assert len(failures) == 1
    assert failures[0].category == "validation"
    assert failures[0].status_code == 400
    assert failures[0].request_id == response.headers["x-request-id"]


def test_legacy_debug_form_field_is_rejected_and_not_returned():
    response = client.post(
        "/detect",
        files={"file": ("meal.png", _meal_image_bytes(), "image/png")},
        data={"labels": "rice", "debug": "true"},
        headers={"x-api-token": "test-token"},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Request contains unsupported fields."}
    assert "debug" not in response.text
    assert "true" not in response.text


def test_fastapi_schema_validation_response_does_not_echo_invalid_input():
    response = client.post(
        "/detect",
        files={"file": ("meal.png", _meal_image_bytes(), "image/png")},
        headers={
            "x-api-token": "test-token",
            "x-request-id": "schema-validation-trace",
        },
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Request validation failed."}
    assert response.headers["x-request-id"] == "schema-validation-trace"
    assert "input" not in response.text



def test_unhandled_application_exception_returns_generic_error_with_request_id():
    request_id = "safe-error-trace"
    isolated_client = TestClient(app, raise_server_exceptions=False)

    with patch(
        "vision_service.modules.health.router.models_loaded",
        side_effect=RuntimeError("credential=private-secret /srv/private/checkpoint"),
    ):
        response = isolated_client.get(
            "/health",
            headers={"x-request-id": request_id},
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal Server Error"}
    assert response.headers["x-request-id"] == request_id
    assert "private-secret" not in response.text
    assert "/srv/private/checkpoint" not in response.text



def test_safe_record_filter_redacts_messages_and_drops_unapproved_payload_fields():
    from vision_service.observability.logging import (
        SafeRecordFilter,
        request_id_context,
    )

    record = logging.LogRecord(
        name="vision_service.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Request failed authorization=Bearer sensitive-token-value",
        args=(),
        exc_info=(RuntimeError, RuntimeError("private traceback"), None),
    )
    record.api_token = "sensitive-api-token"
    record.mask_b64 = "encoded-mask-payload"
    record.image_bytes = b"private-image-bytes"

    context_token = request_id_context.set("request-context-77")
    try:
        assert SafeRecordFilter().filter(record) is True
        payload = json.loads(JsonFormatter().format(record))
    finally:
        request_id_context.reset(context_token)

    serialized = json.dumps(payload)
    assert payload["request_id"] == "request-context-77"
    assert "[REDACTED]" in payload["message"]
    assert "sensitive-token-value" not in serialized
    assert "sensitive-api-token" not in serialized
    assert "encoded-mask-payload" not in serialized
    assert "private-image-bytes" not in serialized
    assert "private traceback" not in serialized
    assert record.exc_info is None
    assert not hasattr(record, "api_token")
    assert not hasattr(record, "mask_b64")
    assert not hasattr(record, "image_bytes")



def test_authentication_failure_does_not_log_or_echo_supplied_token():
    supplied_token = "auth-secret-value-never-log"
    logger, handler = _capture("vision_service.modules.food_analysis.router")
    try:
        response = client.post(
            "/detect",
            files={"file": ("meal.png", _meal_image_bytes(), "image/png")},
            data={"labels": "rice"},
            headers={"x-api-token": supplied_token},
        )
    finally:
        logger.removeHandler(handler)

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid API token."}
    assert supplied_token not in response.text
    serialized_logs = "\n".join(
        JsonFormatter().format(record) for record in handler.records
    )
    assert supplied_token not in serialized_logs
    assert len(handler.records) == 1
    assert handler.records[0].category == "authentication"
    assert handler.records[0].request_id == response.headers["x-request-id"]



def test_service_http_exception_does_not_expose_internal_detail():
    from fastapi import HTTPException

    private_detail = "credential=hidden-secret /var/lib/private/model"

    with patch(
        "vision_service.modules.food_analysis.router.service.analyze_food_image",
        new_callable=AsyncMock,
        side_effect=HTTPException(status_code=500, detail=private_detail),
    ):
        response = client.post(
            "/detect",
            files={"file": ("meal.png", _meal_image_bytes(), "image/png")},
            data={"labels": "rice"},
            headers={"x-api-token": "test-token"},
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "Vision inference could not be completed."}
    assert private_detail not in response.text
    assert "hidden-secret" not in response.text
    assert "/var/lib/private/model" not in response.text
