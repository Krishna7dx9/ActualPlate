# Vision Service serialization contract

This document defines binary serialization details for normal Backend,
browser, and offline benchmark responses. The full top-level success schema,
food-record fields, volume status rules, errors, and request lifecycle are
defined in the [Vision Service response contract](vision-service-response-contract.md).

Values in fields ending in _b64 are bare RFC 4648 Base64 strings encoded as
ASCII. They are not data URIs and contain no MIME prefix.

## Normal application request

The Backend omits include_arrays, so the Vision Service uses the normal
application response format.

| Response field | Payload | Decoded representation |
|---|---|---|
| foods[].mask_b64 | PNG | Single-channel grayscale uint8 mask at source image dimensions. Values are exactly 0 (background) or 255 (food). |
| depth_b64 | PNG | Three-channel uint8 colorized depth preview at source image dimensions. This is visualization, not numerical depth. |
| depth_map_b64 | not included | Raw numerical depth is not returned in the normal application response. |

The Backend validates the mask Base64, PNG signature, decoded image type,
binary value set, non-empty foreground, and source dimensions when the response
contains image_width and image_height. The streaming preview path decodes the
same grayscale PNG contract and skips invalid preview masks without
terminating the complete stream.

## Diagnostic and benchmark request

include_arrays=true is reserved for offline diagnostics and benchmark tools.
It changes the response representation of masks and adds the raw depth array.

| Response field | Payload | Decoded representation |
|---|---|---|
| foods[].mask_b64 | compressed NPZ | The archive has one member named arr: downsampled uint8 mask values 0 or 1. |
| depth_map_b64 | compressed NPZ | The archive has one member named arr: downsampled float32 metric depth in meters. Finite values are positive; NaN represents unknown depth. |
| depth_b64 | PNG | The same colorized depth preview used by the normal response. |

NPZ fields are decoded with NumPy load over a BytesIO created from
Base64-decoded bytes, with allow_pickle=False, and the arr member. The maximum
array side is 512 pixels. Masks use nearest-neighbor interpolation so resizing
never creates fractional or new mask classes. Depth uses area interpolation
weighted by valid-pixel coverage; unknown samples do not enter the average,
and an output pixel with no valid coverage remains NaN.

## Numerical and visualization separation

InferenceResult retains the original Boolean masks and raw floating-point
depth map. Serialization happens once in the application service after
inference and measurement. PNG preview normalization, percentile clipping,
bilateral filtering, and colormap generation happen only in
food_analysis/visualization.py.

The preview is normalized for display and must never be used for volume,
mass, calibration, or numerical depth calculations. The optional NPZ depth
array is separate from the preview and retains metric values (subject only to
the documented valid-pixel-weighted downsampling). The source depth array is
not modified during visualization or serialization.

Depth NaN values are explicit unknowns. Positive finite values are valid.
Positive or negative infinity, non-positive finite depth, malformed arrays,
non-finite mask values, and shape mismatches are rejected. The Vision Service
checks the success status and output buffer returned by every cv2.imencode()
call before Base64 encoding.
