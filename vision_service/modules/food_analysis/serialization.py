import base64
import io

import cv2
import numpy as np

from vision_service.config import MAX_ARRAY_SIDE


def encode_npz(array: np.ndarray) -> str:
    """Encode a NumPy array as a compressed NPZ Base64 payload."""
    buffer = io.BytesIO()
    np.savez_compressed(buffer, arr=array)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def downsample_u8(array: np.ndarray, max_side: int = MAX_ARRAY_SIDE) -> np.ndarray:
    """Downsample categorical/binary arrays without inventing new classes."""
    height, width = array.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_side:
        return array
    scale = max_side / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(
        array,
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST,
    )


def downsample_f32(array: np.ndarray, max_side: int = MAX_ARRAY_SIDE) -> np.ndarray:
    """Downsample continuous float maps using area interpolation."""
    height, width = array.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_side:
        return array
    scale = max_side / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(
        array,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def encode_mask_png(mask: np.ndarray) -> str:
    """Encode a binary segmentation mask as PNG Base64."""
    mask_uint8 = (mask * 255).astype(np.uint8)
    encoded, buffer = cv2.imencode(".png", mask_uint8)
    if not encoded or not isinstance(buffer, np.ndarray) or buffer.size == 0:
        raise RuntimeError("Unable to encode segmentation mask.")
    return base64.b64encode(buffer).decode("utf-8")


def encode_png_base64(array: np.ndarray, *, error_message: str) -> str:
    """Encode an image as PNG Base64 and reject incomplete OpenCV output."""
    encoded, buffer = cv2.imencode(".png", array)
    if not encoded or not isinstance(buffer, np.ndarray) or buffer.size == 0:
        raise RuntimeError(error_message)
    return base64.b64encode(buffer).decode("utf-8")
