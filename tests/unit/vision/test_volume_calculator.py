import numpy as np
import pytest

from vision_service.modules.food_analysis.volume_calculator import calculate_food_volume


def test_calculate_food_volume_uses_food_specific_diameter_and_thickness():
    depth = np.tile(np.linspace(1.0, 2.0, 100, dtype=np.float32), (100, 1))
    mask = np.ones((100, 100), dtype=bool)

    result = calculate_food_volume(
        depth_map=depth,
        mask=mask,
        bbox=[10.0, 10.0, 110.0, 110.0],
        thickness_cm=5.0,
        diameter_cm=10.0,
    )

    assert result["volume_status"] == "valid"
    assert result["volume_cm3"] > 0
    assert result["scale_factor_applied"] == pytest.approx(0.1)


def test_calculate_food_volume_rejects_invalid_bbox():
    depth = np.ones((10, 10), dtype=np.float32)
    mask = np.ones((10, 10), dtype=bool)

    result = calculate_food_volume(
        depth_map=depth,
        mask=mask,
        bbox=[1.0, 1.0, 1.0, 5.0],
        thickness_cm=2.0,
        diameter_cm=4.0,
    )

    assert result == {
        "volume_cm3": None,
        "volume_status": "unreliable",
        "volume_error": "Insufficient finite depth or invalid bounding box",
    }


def test_calculate_food_volume_returns_unreliable_for_zero_height():
    depth = np.ones((10, 10), dtype=np.float32)
    mask = np.ones((10, 10), dtype=bool)

    result = calculate_food_volume(
        depth_map=depth,
        mask=mask,
        bbox=[0.0, 0.0, 10.0, 10.0],
        thickness_cm=2.0,
        diameter_cm=4.0,
    )

    assert result["volume_cm3"] is None
    assert result["volume_status"] == "unreliable"


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_calculate_food_volume_rejects_invalid_physical_measurements(value):
    depth = np.ones((10, 10), dtype=np.float32)
    mask = np.ones((10, 10), dtype=bool)

    with pytest.raises(ValueError):
        calculate_food_volume(
            depth_map=depth,
            mask=mask,
            bbox=[0.0, 0.0, 10.0, 10.0],
            thickness_cm=value,
            diameter_cm=4.0,
        )
