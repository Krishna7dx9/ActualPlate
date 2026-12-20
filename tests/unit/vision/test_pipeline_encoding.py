import base64
import io
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from vision_service.modules.food_analysis.serialization import (
    downsample_depth,
    downsample_mask,
    encode_mask_png,
    encode_npz,
    encode_png_base64,
)


def _decode_npz(payload: str) -> np.ndarray:
    raw = base64.b64decode(payload, validate=True)
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        assert archive.files == ["arr"]
        return archive["arr"]


def test_npz_round_trip_preserves_binary_mask_and_raw_depth():
    mask = np.array([[0, 1, 1], [1, 0, 1]], dtype=np.uint8)
    depth = np.array(
        [[1.25, np.nan, 2.5], [3.75, 4.0, 5.5]],
        dtype=np.float32,
    )

    decoded_mask = _decode_npz(encode_npz(mask))
    decoded_depth = _decode_npz(encode_npz(depth))

    assert decoded_mask.dtype == np.uint8
    assert np.array_equal(decoded_mask, mask)
    assert decoded_depth.dtype == np.float32
    assert np.array_equal(np.isnan(decoded_depth), np.isnan(depth))
    assert np.allclose(decoded_depth[np.isfinite(depth)], depth[np.isfinite(depth)])


@pytest.mark.parametrize(
    "array",
    [
        np.empty((0, 2), dtype=np.uint8),
        np.ones(4, dtype=np.uint8),
        np.ones((2, 2), dtype=np.bool_),
        np.ones((2, 2), dtype=np.int32),
        np.ones((2, 2), dtype=np.complex64),
        np.array([[0, 2]], dtype=np.uint8),
        np.array([[np.inf]], dtype=np.float32),
        np.array([[0.0]], dtype=np.float32),
        np.array([[-1.0]], dtype=np.float32),
        np.full((2, 2), np.nan, dtype=np.float32),
    ],
)
def test_encode_npz_rejects_empty_malformed_or_out_of_contract_arrays(array):
    with pytest.raises(ValueError):
        encode_npz(array)


def test_downsample_mask_uses_nearest_neighbor_without_inventing_classes():
    mask = np.array(
        [
            [0, 0, 1, 1],
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 1, 0, 0],
        ],
        dtype=np.bool_,
    )

    result = downsample_mask(mask, max_side=2)

    assert result.dtype == np.uint8
    assert result.shape == (2, 2)
    assert np.array_equal(result, np.array([[0, 1], [1, 0]], dtype=np.uint8))
    assert set(np.unique(result).tolist()) <= {0, 1}


@pytest.mark.parametrize(
    ("mask", "max_side"),
    [
        (np.empty((0, 2), dtype=np.bool_), 2),
        (np.ones((2, 2), dtype=np.uint8), 2),
        (np.ones((2, 2, 1), dtype=np.bool_), 2),
        (np.ones((2, 2), dtype=np.bool_), 0),
        (np.ones((2, 2), dtype=np.bool_), True),
    ],
)
def test_downsample_mask_rejects_invalid_arrays_and_limits(mask, max_side):
    with pytest.raises(ValueError):
        downsample_mask(mask, max_side=max_side)


def test_downsample_depth_uses_valid_weighted_area_interpolation():
    depth = np.array(
        [
            [np.nan, np.nan, 3.0, 3.0],
            [np.nan, np.nan, 3.0, 3.0],
            [5.0, 5.0, 7.0, 7.0],
            [5.0, 5.0, 7.0, 7.0],
        ],
        dtype=np.float32,
    )

    result = downsample_depth(depth, max_side=2)

    assert result.dtype == np.float32
    assert result.shape == (2, 2)
    assert np.isnan(result[0, 0])
    assert np.allclose(result[0, 1:], [3.0])
    assert np.allclose(result[1], [5.0, 7.0])


@pytest.mark.parametrize(
    "depth",
    [
        np.empty((0, 2), dtype=np.float32),
        np.ones(4, dtype=np.float32),
        np.ones((2, 2), dtype=np.int32),
        np.ones((2, 2), dtype=np.complex64),
        np.full((2, 2), np.inf, dtype=np.float32),
        np.full((2, 2), -np.inf, dtype=np.float32),
        np.zeros((2, 2), dtype=np.float32),
        np.full((2, 2), -1.0, dtype=np.float32),
        np.full((2, 2), np.nan, dtype=np.float32),
    ],
)
def test_downsample_depth_rejects_invalid_or_unknown_only_arrays(depth):
    with pytest.raises(ValueError):
        downsample_depth(depth, max_side=1)


@pytest.mark.parametrize(
    "encode_result",
    [
        (False, np.array([1], dtype=np.uint8)),
        (True, None),
        (True, np.array([], dtype=np.uint8)),
    ],
)
def test_encode_mask_png_rejects_failed_or_empty_encoder_output(encode_result):
    with patch(
        "vision_service.modules.food_analysis.serialization.cv2.imencode",
        return_value=encode_result,
    ):
        with pytest.raises(RuntimeError, match="Unable to encode segmentation mask"):
            encode_mask_png(np.ones((2, 2), dtype=bool))


def test_encode_mask_png_round_trip_is_grayscale_binary_png():
    mask = np.array([[False, True], [True, False]], dtype=np.bool_)

    payload = encode_mask_png(mask)
    decoded_bytes = base64.b64decode(payload, validate=True)
    decoded = cv2.imdecode(
        np.frombuffer(decoded_bytes, dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )

    assert decoded_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert decoded is not None
    assert decoded.shape == mask.shape
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded, mask.astype(np.uint8) * 255)


@pytest.mark.parametrize(
    "encode_result",
    [
        (False, np.array([1], dtype=np.uint8)),
        (True, None),
        (True, np.array([], dtype=np.uint8)),
    ],
)
def test_encode_png_base64_rejects_failed_or_empty_encoder_output(encode_result):
    with patch(
        "vision_service.modules.food_analysis.serialization.cv2.imencode",
        return_value=encode_result,
    ):
        with pytest.raises(RuntimeError, match="preview"):
            encode_png_base64(
                np.zeros((2, 2, 3), dtype=np.uint8),
                error_message="Unable to encode depth preview.",
            )


def test_encode_png_base64_round_trip_preserves_preview_dimensions():
    preview = np.zeros((5, 7, 3), dtype=np.uint8)
    preview[1:4, 2:6] = (12, 80, 220)

    payload = encode_png_base64(preview, error_message="preview failed")
    decoded_bytes = base64.b64decode(payload, validate=True)
    decoded = cv2.imdecode(
        np.frombuffer(decoded_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    assert decoded_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert decoded is not None
    assert decoded.shape == preview.shape
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded, preview)


@pytest.mark.parametrize(
    "array",
    [
        np.empty((0, 2, 3), dtype=np.uint8),
        np.zeros((2, 2), dtype=np.uint8),
        np.zeros((2, 2, 4), dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.float32),
    ],
)
def test_encode_png_base64_rejects_malformed_visualization_arrays(array):
    with pytest.raises(ValueError):
        encode_png_base64(array, error_message="preview failed")
