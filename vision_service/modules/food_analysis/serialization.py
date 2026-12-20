import base64
import io

import cv2
import numpy as np

from vision_service.config import MAX_ARRAY_SIDE


def _validate_max_side(max_side: int) -> None:
    if (
        not isinstance(max_side, int)
        or isinstance(max_side, bool)
        or max_side <= 0
    ):
        raise ValueError("max_side must be a positive integer.")


def _validate_mask(mask: np.ndarray) -> None:
    if (
        not isinstance(mask, np.ndarray)
        or mask.ndim != 2
        or mask.size == 0
        or mask.dtype != np.bool_
    ):
        raise ValueError("mask must be a non-empty 2D boolean array.")


def _validated_depth_map(depth_map: np.ndarray) -> np.ndarray:
    if (
        not isinstance(depth_map, np.ndarray)
        or depth_map.ndim != 2
        or depth_map.size == 0
        or not np.issubdtype(depth_map.dtype, np.floating)
    ):
        raise ValueError("depth map must be a non-empty 2D real floating-point array.")

    if np.isinf(depth_map).any():
        raise ValueError("depth map must not contain infinite values.")

    valid_depth = np.isfinite(depth_map)
    if not valid_depth.any() or np.any(depth_map[valid_depth] <= 0):
        raise ValueError("depth map must contain positive finite values or NaN unknowns.")

    with np.errstate(over="ignore", invalid="ignore"):
        depth_float32 = depth_map.astype(np.float32, copy=True)

    converted_valid = np.isfinite(depth_float32)
    if (
        not converted_valid.any()
        or np.isinf(depth_float32).any()
        or np.any(depth_float32[converted_valid] <= 0)
        or not np.array_equal(valid_depth, converted_valid)
    ):
        raise ValueError("depth map cannot be represented safely as float32.")

    return depth_float32


def downsample_mask(
    mask: np.ndarray,
    max_side: int = MAX_ARRAY_SIDE,
) -> np.ndarray:
    """Return a uint8 0/1 mask, using nearest-neighbor sampling only."""
    _validate_mask(mask)
    _validate_max_side(max_side)

    mask_u8 = mask.astype(np.uint8)
    height, width = mask_u8.shape
    longest_side = max(height, width)
    if longest_side <= max_side:
        return mask_u8

    scale = max_side / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    try:
        resized = cv2.resize(
            mask_u8,
            (new_width, new_height),
            interpolation=cv2.INTER_NEAREST,
        )
    except cv2.error as exc:
        raise ValueError("Unable to downsample segmentation mask.") from exc

    if resized.shape != (new_height, new_width) or not np.isin(
        resized, (0, 1)
    ).all():
        raise ValueError("Mask downsampling produced an invalid categorical array.")
    return resized


def downsample_depth(
    depth_map: np.ndarray,
    max_side: int = MAX_ARRAY_SIDE,
) -> np.ndarray:
    """Downsample metric depth with valid-pixel-weighted area interpolation.

    NaN is the explicit representation for unknown depth. Invalid pixels do
    not contribute zero-valued samples to area averages, and output pixels
    with no valid source coverage remain NaN.
    """
    depth = _validated_depth_map(depth_map)
    _validate_max_side(max_side)

    height, width = depth.shape
    longest_side = max(height, width)
    if longest_side <= max_side:
        return depth

    scale = max_side / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    valid = np.isfinite(depth)

    weighted_depth = np.where(valid, depth, 0.0).astype(np.float32)
    valid_coverage = valid.astype(np.float32)

    try:
        resized_weighted_depth = cv2.resize(
            weighted_depth,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA,
        )
        resized_coverage = cv2.resize(
            valid_coverage,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA,
        )
    except cv2.error as exc:
        raise ValueError("Unable to downsample depth map.") from exc

    result = np.full((new_height, new_width), np.nan, dtype=np.float32)
    np.divide(
        resized_weighted_depth,
        resized_coverage,
        out=result,
        where=resized_coverage > 0,
    )
    return result


def encode_npz(array: np.ndarray) -> str:
    """Encode a validated mask or raw metric-depth array as Base64 NPZ.

    The archive contains exactly one member named arr. Masks are uint8
    with values 0/1. Depth is float32 meters; NaN represents unknown depth.
    """
    if not isinstance(array, np.ndarray) or array.ndim != 2 or array.size == 0:
        raise ValueError("NPZ payload must be a non-empty 2D NumPy array.")

    if array.dtype == np.uint8:
        if not np.isin(array, (0, 1)).all():
            raise ValueError("NPZ mask arrays must contain only uint8 values 0 and 1.")
    elif array.dtype == np.float32:
        _validated_depth_map(array)
    else:
        raise ValueError(
            "NPZ arrays must be uint8 binary masks or float32 metric depth maps."
        )

    buffer = io.BytesIO()
    np.savez_compressed(buffer, arr=np.ascontiguousarray(array))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _encode_png(array: np.ndarray, error_message: str) -> str:
    try:
        encoded, buffer = cv2.imencode(".png", array)
    except cv2.error as exc:
        raise RuntimeError(error_message) from exc

    if (
        not encoded
        or not isinstance(buffer, np.ndarray)
        or buffer.dtype != np.uint8
        or buffer.size == 0
    ):
        raise RuntimeError(error_message)

    return base64.b64encode(buffer.tobytes()).decode("ascii")


def encode_mask_png(mask: np.ndarray) -> str:
    """Encode a binary mask as a grayscale PNG Base64 payload (0 or 255)."""
    _validate_mask(mask)
    mask_uint8 = mask.astype(np.uint8) * np.uint8(255)
    return _encode_png(mask_uint8, "Unable to encode segmentation mask.")


def encode_png_base64(array: np.ndarray, *, error_message: str) -> str:
    """Encode an HxWx3 uint8 visualization as a bare PNG Base64 payload."""
    if (
        not isinstance(array, np.ndarray)
        or array.ndim != 3
        or array.shape[2] != 3
        or array.size == 0
        or array.dtype != np.uint8
    ):
        raise ValueError("PNG visualization must be a non-empty HxWx3 uint8 array.")

    return _encode_png(array, error_message)
