# Vision Service inference request validation

The Vision Service validates each `POST /detect` request before invoking model
initialization or GPU inference. It accepts one image and the existing
multipart form contract; it does not rewrite uploaded images.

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
- `debug`: optional boolean.
- `focal_px`: optional positive finite number.
- `scale_map`: optional JSON object keyed by food label.

Unknown fields and repeated scalar fields are rejected. Invalid form types,
including a non-numeric focal override, return a 4xx response.

Each `scale_map` entry accepts only `diameter` and `thickness`. Supplied
measurements must be positive finite numbers. Missing or explicit null
measurements remain unavailable; the service never invents physical
dimensions. A food without the measurements required for volume calculation
continues to have an unreliable volume result rather than a fabricated value.
