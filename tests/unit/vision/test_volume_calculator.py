import numpy as np
import pytest

from vision_service.modules.food_analysis.volume_calculator import calculate_food_volume


def _valid_inputs():
    depth = np.array(
        [[1.0, 1.5], [2.0, 2.0]],
        dtype=np.float32,
    )
    mask = np.ones((2, 2), dtype=bool)
    return depth, mask


def _calculate(depth, mask, *, bbox=(0, 0, 2, 2), thickness=3.0, diameter=4.0):
    return calculate_food_volume(
        depth_map=depth,
        mask=mask,
        bbox=bbox,
        thickness_cm=thickness,
        diameter_cm=diameter,
    )


def test_calculate_food_volume_matches_known_output_of_selected_formula():
    depth, mask = _valid_inputs()

    result = _calculate(depth, mask)

    # normalized heights are [1, 0.5, 0, 0] * 3 cm;
    # pixel area is (4 cm / 2 px)^2 = 4 cm^2; volume = 18 cm^3.
    assert result["volume_status"] == "valid"
    assert result["volume_cm3"] == pytest.approx(18.0)
    assert result["scale_factor_applied"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("thickness", None),
        ("thickness", 0),
        ("thickness", -1),
        ("thickness", float("nan")),
        ("thickness", float("inf")),
        ("thickness", True),
        ("diameter", None),
        ("diameter", 0),
        ("diameter", -1),
        ("diameter", float("nan")),
        ("diameter", float("inf")),
        ("diameter", True),
    ],
)
def test_calculate_food_volume_rejects_missing_or_invalid_physical_measurements(field, value):
    depth, mask = _valid_inputs()
    kwargs = {"thickness": 3.0, "diameter": 4.0}
    kwargs[field] = value

    with pytest.raises(ValueError, match="positive finite"):
        _calculate(
            depth,
            mask,
            thickness=kwargs["thickness"],
            diameter=kwargs["diameter"],
        )


@pytest.mark.parametrize(
    "depth",
    [
        np.array([], dtype=np.float32),
        np.ones((2, 2, 1), dtype=np.float32),
        np.ones((2, 2), dtype=bool),
        np.ones((2, 2), dtype=complex),
        np.ones((2, 2), dtype=object),
    ],
)
def test_calculate_food_volume_rejects_malformed_depth_maps(depth):
    _, mask = _valid_inputs()
    with pytest.raises(ValueError, match="Depth map"):
        _calculate(depth, mask)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), 0.0, -1.0],
)
def test_calculate_food_volume_marks_invalid_depth_as_unreliable(invalid_value):
    depth, mask = _valid_inputs()
    depth[0, 0] = invalid_value

    result = _calculate(depth, mask)

    assert result["volume_cm3"] is None
    assert result["volume_status"] == "unreliable"


def test_calculate_food_volume_allows_unknown_depth_only_outside_food_mask():
    depth, mask = _valid_inputs()
    depth[0, 0] = 0.5
    mask[0, 0] = False
    depth[1, 1] = np.nan
    mask[1, 1] = False

    result = _calculate(depth, mask)

    assert result["volume_status"] == "valid"
    assert result["volume_cm3"] > 0


@pytest.mark.parametrize(
    "mask",
    [
        np.ones((1, 2), dtype=bool),
        np.ones((2, 2), dtype=np.uint8),
        np.ones((2, 2), dtype=bool).T[:1, :],
        np.zeros((2, 2), dtype=bool),
    ],
)
def test_calculate_food_volume_rejects_or_marks_invalid_masks(mask):
    depth, _ = _valid_inputs()

    if mask.shape != depth.shape or mask.dtype != np.bool_:
        with pytest.raises(ValueError, match="Food mask"):
            _calculate(depth, mask)
    else:
        result = _calculate(depth, mask)
        assert result["volume_cm3"] is None
        assert result["volume_status"] == "unreliable"


def test_calculate_food_volume_marks_single_pixel_mask_unreliable():
    depth, mask = _valid_inputs()
    mask[:] = False
    mask[0, 0] = True

    result = _calculate(depth, mask)

    assert result["volume_cm3"] is None
    assert "insufficient pixels" in result["volume_error"]


@pytest.mark.parametrize(
    "bbox",
    [
        None,
        [0, 0, 0, 2],
        [0, 0, 2, 0],
        [-1, 0, 2, 2],
        [0, -1, 2, 2],
        [0, 0, 3, 2],
        [0, 0, 2, 3],
        [0, 0, float("inf"), 2],
        [0, 0, 2],
        [0, 0, 1, True],
    ],
)
def test_calculate_food_volume_marks_invalid_or_incompatible_bounding_boxes_unreliable(bbox):
    depth, mask = _valid_inputs()

    result = _calculate(depth, mask, bbox=bbox)

    assert result["volume_cm3"] is None
    assert result["volume_status"] == "unreliable"


def test_calculate_food_volume_rejects_box_that_does_not_overlap_food_mask():
    depth, mask = _valid_inputs()
    mask[:] = False
    mask[1, 1] = True
    mask[1, 0] = True

    result = _calculate(depth, mask, bbox=(0, 0, 1, 1))

    assert result["volume_cm3"] is None
    assert result["volume_status"] == "unreliable"
    assert "does not overlap" in result["volume_error"]


def test_calculate_food_volume_returns_unreliable_when_depth_has_no_variation():
    depth = np.full((2, 2), 1.0, dtype=np.float32)
    mask = np.ones((2, 2), dtype=bool)

    result = _calculate(depth, mask)

    assert result["volume_cm3"] is None
    assert result["volume_status"] == "unreliable"


@pytest.mark.parametrize(
    ("thickness", "diameter"),
    [
        (1e308, 1e308),
        (1e308, 1e200),
        (1e200, 1e308),
    ],
)
def test_calculate_food_volume_handles_arithmetic_overflow(thickness, diameter):
    depth, mask = _valid_inputs()

    result = _calculate(
        depth,
        mask,
        thickness=thickness,
        diameter=diameter,
    )

    assert result["volume_cm3"] is None
    assert result["volume_status"] == "unreliable"


def test_calculate_food_volume_has_no_physical_or_camera_defaults():
    depth, mask = _valid_inputs()

    with pytest.raises(ValueError):
        calculate_food_volume(
            depth_map=depth,
            mask=mask,
            bbox=[0, 0, 2, 2],
            thickness_cm=None,
            diameter_cm=4.0,
        )
