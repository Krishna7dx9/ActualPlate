# Vision Service inference request validation

The Vision Service exposes API version `2.0.0`. This is a breaking
contract revision: the unused `focal_px` request field and
`focal_length_px` response field are removed. The Backend caller in this
repository was verified not to depend on either field.

The service validates each `POST /detect` request before invoking model
initialization or GPU inference. It accepts one image and the multipart form
contract documented below; it does not rewrite uploaded images.

## Supported image inputs

The service supports single-frame JPEG, PNG, and WebP images. The actual image
format is identified from the file content and must match the declared MIME
type. Filenames are not used to determine the format.

Original image bytes are passed to the inference pipeline unchanged. The
pipeline decodes the image and converts it to RGB in memory; no JPEG-only
normalization or intermediate re-encoding is performed.

Animated images and unsupported formats are rejected.

## Default resource limits

| Setting | Default |
|---|---:|
| `MAX_IMAGE_UPLOAD_MB` | 10 MiB |
| `VISION_MAX_IMAGE_WIDTH` | 8192 pixels |
| `VISION_MAX_IMAGE_HEIGHT` | 8192 pixels |
| `VISION_MAX_IMAGE_PIXELS` | 20,000,000 pixels |

Set the same `MAX_IMAGE_UPLOAD_MB` limit in the Backend and Vision Service
runtime environments. The Vision Service checks the multipart parser's file
size when available and always performs a bounded read of at most the
configured limit plus one byte before rejecting an oversized file.

Dimension and pixel limits are checked from image metadata before full decode.
Malformed files and Pillow decompression-bomb conditions are mapped to
controlled client errors.

## Form contract

Supported multipart fields:

- `file`: exactly one image file.
- `labels`: comma-delimited, non-blank, unique food labels.
- `include_arrays`: optional boolean.
- `scale_map`: optional JSON object keyed by food label.

Unknown fields and repeated scalar fields are rejected. The legacy `focal_px`
field is rejected as an unsupported field.

Each `scale_map` entry accepts only `diameter` and `thickness`. Supplied
measurements must be positive finite numbers. Missing or explicit null
measurements remain unavailable; the service never invents physical
dimensions. A food without the measurements required for volume calculation
continues to have an unreliable volume result rather than a fabricated value.


The response serialization formats, including the distinct normal and
include_arrays=true payload contracts consumed by Backend, Web, and benchmark
clients, are documented in
[Vision Service response contract](vision-service-response-contract.md) and
[Vision Service serialization contract](vision-service-serialization.md).


Application-wide request correlation, structured logs, event fields, and safe
HTTP error behavior are described in
[Vision Service observability](vision-service-observability.md).
