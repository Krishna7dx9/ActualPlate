import numpy as np
import pytest

from vision_service.modules.food_analysis.visualization import create_depth_preview


def test_depth_preview_is_visual_only_and_does_not_mutate_raw_depth():
    depth = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, np.nan, 6.0],
            [7.0, 8.0, 9.0],
        ],
        dtype=np.float32,
    )
    original = depth.copy()
    mask = np.zeros((3, 3), dtype=np.bool_)
    mask[:2, :2] = True

    preview = create_depth_preview(depth, [mask])

    assert preview.shape == (3, 3, 3)
    assert preview.dtype == np.uint8
    assert np.array_equal(np.isnan(depth), np.isnan(original))
    assert np.allclose(depth[np.isfinite(original)], original[np.isfinite(original)])
    assert np.array_equal(preview[1, 1], np.zeros(3, dtype=np.uint8))


def test_depth_preview_handles_constant_valid_depth_without_nan_output():
    depth = np.full((4, 4), 2.5, dtype=np.float32)
    mask = np.ones((4, 4), dtype=np.bool_)

    preview = create_depth_preview(depth, [mask])

    assert preview.shape == (4, 4, 3)
    assert preview.dtype == np.uint8
    assert np.isfinite(preview).all()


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
        np.full((2, 2), np.nan, dtype=np.float32),
    ],
)
def test_depth_preview_rejects_invalid_depth_arrays(depth):
    with pytest.raises(ValueError):
        create_depth_preview(depth, [])


@pytest.mark.parametrize(
    "masks",
    [
        None,
        [np.ones((2, 2), dtype=np.uint8)],
        [np.ones((1, 2), dtype=np.bool_)],
        [np.zeros((2, 2), dtype=np.bool_)],
        [np.ones((2, 2, 1), dtype=np.bool_)],
    ],
)
def test_depth_preview_rejects_invalid_or_mismatched_masks(masks):
    with pytest.raises(ValueError):
        create_depth_preview(np.ones((2, 2), dtype=np.float32), masks)
