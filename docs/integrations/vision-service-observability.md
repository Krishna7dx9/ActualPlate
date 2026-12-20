# Vision Service observability and error handling

## Request correlation

Every HTTP request receives an X-Request-ID. A valid incoming value is
preserved when it contains 1–128 ASCII letters, digits, periods, underscores,
colons, or hyphens. Missing or invalid values are replaced with a 32-character
lowercase hexadecimal identifier.

The identifier is available as request state, is returned in the response
header, is included in /detect response JSON as request_id, and is attached
to application log records through request context. The middleware does not
log request headers or request bodies.

## Structured logs

Vision Service application logs are JSON lines written to the configured
stream handler. LOG_LEVEL supports DEBUG, INFO, WARNING, ERROR, and
CRITICAL; the default is INFO.

Common fields include UTC timestamp, level, logger, event, message,
and request_id. Request completion records include method, path,
status_code, and duration_ms.

Model lifecycle events:
- vision_models_initialization_started
- vision_model_load_started
- vision_model_load_succeeded
- vision_model_load_failed
- vision_models_initialization_succeeded
- vision_models_initialization_failed

Inference stage events use vision_inference_stage_started,
vision_inference_stage_completed, and vision_inference_stage_failed,
with inference_stage and elapsed duration_ms. Stages are detection,
segmentation, and depth estimation.

Validation and processing failures use controlled category values such as
authentication, validation, model_initialization, inference, and
internal_error. Exception type names may be recorded; exception messages,
tracebacks, request data, image bytes, encoded masks, and credentials are not.

## Client error contract

- Authentication failures return HTTP 401 with a fixed authentication detail.
- Invalid request fields or images return controlled 4xx details.
- Model initialization failures return HTTP 503 with "Vision models are not ready."
- Inference failures return HTTP 500 with "Vision inference could not be completed."
- Unexpected application failures return HTTP 500 with "Internal Server Error".

Client responses never include exception messages, tracebacks, local paths,
credentials, or debug payloads. A request ID is provided in X-Request-ID so
the corresponding structured log events can be located safely.
