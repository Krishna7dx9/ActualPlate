# Vision Service response contract

This is the authoritative success and error response contract for
`POST /detect`. The Backend request format is unchanged: it sends one image,
comma-delimited `labels`, and an optional JSON `scale_map`. It does not send
`include_arrays`, so normal Backend requests receive the normal response
described below.

The Vision Service validates its serialized success response before returning
it. `VisionServiceClient` independently validates the same normal response
before Backend processing. The response types are declared in
`vision_service/modules/food_analysis/types.py`; validation lives in
`vision_service/modules/food_analysis/contracts.py`.

## Normal success response

The JSON object contains exactly these top-level fields:

| Field | Type | Contract |
|---|---|---|
| `foods` | array | One record per detected food region. Empty array is a valid no-food result. |
| `image_width` | integer | Original source-image width in pixels; positive and no greater than 8192. |
| `image_height` | integer | Original source-image height in pixels; positive and no greater than 8192. |
| `depth_unit` | string | Always `"meters"`. |
| `request_id` | string | Same request ID returned in the `X-Request-ID` response header. |
| `depth_b64` | string or null | Bare Base64 PNG depth visualization. Null is valid when no food/depth result exists. |

The source image is additionally limited to 20,000,000 pixels. Vision Service
runtime limits may be lower, but must not exceed these response-contract
ceilings unless the Backend contract is deliberately updated.

### Food record

Each item in `foods` contains the following required fields:

| Field | Type | Units / constraints |
|---|---|---|
| `label` | string | Trimmed, printable, non-empty, comma-free, at most 100 characters. Compatible with Backend food-label normalization and matching. |
| `score` | number | Finite confidence in the inclusive range 0–1. |
| `mask_pixels` | integer | Positive foreground-pixel count in the source-resolution mask. |
| `depth_m` | object | Exactly `min`, `median`, and `max`; positive finite meters, or all three null when the food region has no valid depth pixels. |
| `bbox` | array or null | Four finite source-image `[x1, y1, x2, y2]` pixel coordinates. |
| `mask_b64` | string | Bare Base64 PNG; one-channel grayscale uint8, source-image dimensions, values 0 or 255. Foreground count must equal `mask_pixels`. |
| `volume_cm3` | number or null | Positive finite cubic centimeters when valid; null when unreliable. |
| `volume_status` | string | Exactly `"valid"` or `"unreliable"`. |

Conditional volume fields:

- `scale_factor_applied`: positive finite centimeters per pixel; required only when
  `volume_status == "valid"`.
- `volume_error`: non-empty reason; required only when
  `volume_status == "unreliable"`.

A valid volume cannot have a `volume_error`. An unreliable volume cannot have a
`scale_factor_applied` value and must have `volume_cm3: null`. The Backend
uses only records with `volume_status == "valid"` and a positive finite
`volume_cm3` for nutrition mass calculation.

### Depth preview

`depth_b64` is a bare RFC 4648 Base64 string. Decoding it produces a PNG with
shape `(image_height, image_width, 3)` and uint8 pixels. It is a colorized
visualization, not numerical depth, and must not be used for volume or
calibration. A response with detected foods must include this preview.

## Diagnostic response

`include_arrays=true` is reserved for offline benchmark and diagnostic
clients. It preserves the normal top-level fields and adds
`depth_map_b64`. It changes each `foods[].mask_b64` from PNG to compressed
NPZ. The Backend does not use this mode.

| Field | Encoding | Decoded array |
|---|---|---|
| `foods[].mask_b64` | Base64 NPZ | Exactly one archive member named `arr`; downsampled 2D uint8 values 0 or 1. |
| `depth_map_b64` | Base64 NPZ | Exactly one archive member named `arr`; downsampled 2D float32 metric depth in meters. Positive finite values are valid; NaN represents unknown depth. |
| `depth_b64` | Base64 PNG | Same source-resolution colorized preview as normal responses. |

NPZ arrays have a maximum side length of 512 pixels. Mask and depth arrays use
the same downsampled dimensions. `depth_map_b64` is required in diagnostic
responses and may be null only when the result has no detections/depth map.
Consumers must load NPZ with `allow_pickle=False`.

The diagnostic mask's foreground count is not comparable to source-resolution
`mask_pixels` because the diagnostic mask is downsampled.

## Error response

All non-success HTTP responses use FastAPI's JSON error shape:

```json
{"detail": "A fixed, safe public error message."}
```

The error object contains exactly one non-empty string field, `detail`.
Examples include request validation (400/413/415), authentication (401),
model-not-ready (503), inference failure (500), and framework validation
(422). Internal exception text, paths, stack traces, credentials, and model
details are not part of the public contract.

The Backend calls `raise_for_status()` and maps unsuccessful HTTP responses
to `VisionServiceError`; it does not depend on parsing internal worker error
messages. A successful response must not contain the legacy `error` field.

## Request and resource lifecycle

The Backend preserves the existing multipart request: the original image
bytes, labels, and optional scale map are sent without a new request-field
requirement. The Vision Service reads the upload into bounded in-memory bytes;
the inference pipeline decodes from `BytesIO`. Backend image validation also
passes immutable `ValidatedImage.content` bytes into the pipeline. Neither
application path writes image bytes, masks, or depth maps to application-owned
temporary files.

Starlette's multipart parser may use a spooled upload object internally. The
request lifecycle closes that object after both successful and failed
requests; the contract tests verify closure and verify that small image
uploads remain in memory. The installer script's scoped temporary directory
is unrelated to request processing.

The only supported inference HTTP entry point is `POST /detect`. The old
prediction route and former `backend/app/services` and
`backend/app/api/routes` entry points are not part of the current runtime.
