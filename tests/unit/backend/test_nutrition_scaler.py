import math

import pytest

from backend.app.modules.nutrition.nutrition_scaler import (
    NutritionScalingError,
    scale_nutrition_to_mass,
)


def nutrition_record():
    return {
        "food_name": "Apple",
        "food_id": "123",
        "reference_serving": {
            "description": "100 g",
            "grams": 100.0,
            "unit": "g",
            "calories": 52.0,
            "protein": 0.3,
            "fat": 0.2,
            "carbohydrate": 14.0,
            "fiber": 2.4,
            "sugar": 10.0,
            "sodium": 1.0,
        },
    }


def test_standalone_search_returns_reference_serving_nutrition():
    result = scale_nutrition_to_mass(nutrition_record())

    assert result["mass_g"] == 100.0
    assert result["scale_factor"] == 1.0
    assert result["nutrition"] == {
        "calories": 52.0,
        "protein": 0.3,
        "fat": 0.2,
        "carbohydrate": 14.0,
        "fiber": 2.4,
        "sugar": 10.0,
        "sodium": 1.0,
    }


def test_image_analysis_scales_reference_nutrition_to_estimated_mass():
    result = scale_nutrition_to_mass(nutrition_record(), mass_g=200.0)

    assert result["mass_g"] == 200.0
    assert result["scale_factor"] == 2.0
    assert result["nutrition"]["calories"] == 104.0
    assert result["nutrition"]["protein"] == 0.6
    assert result["nutrition"]["carbohydrate"] == 28.0
    assert result["nutrition"]["sodium"] == 2.0


@pytest.mark.parametrize("bad_value", [0, -1, True, float("nan"), float("inf"), "100"])
def test_invalid_reference_weights_are_rejected(bad_value):
    data = nutrition_record()
    data["reference_serving"]["grams"] = bad_value

    with pytest.raises(NutritionScalingError):
        scale_nutrition_to_mass(data)


@pytest.mark.parametrize("bad_value", [0, -1, True, float("nan"), float("inf"), "200"])
def test_invalid_estimated_weights_are_rejected(bad_value):
    with pytest.raises(NutritionScalingError):
        scale_nutrition_to_mass(nutrition_record(), mass_g=bad_value)


@pytest.mark.parametrize(
    "bad_value",
    [-1, True, float("nan"), float("inf"), "52", None],
)
def test_invalid_nutrient_values_are_rejected(bad_value):
    data = nutrition_record()
    data["reference_serving"]["calories"] = bad_value

    with pytest.raises(NutritionScalingError):
        scale_nutrition_to_mass(data)


def test_missing_required_nutrient_is_rejected():
    data = nutrition_record()
    del data["reference_serving"]["sodium"]

    with pytest.raises(NutritionScalingError, match="sodium"):
        scale_nutrition_to_mass(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("description", ""),
        ("unit", "ml"),
        ("grams", None),
    ],
)
def test_invalid_reference_serving_metadata_is_rejected(field, value):
    data = nutrition_record()
    data["reference_serving"][field] = value

    with pytest.raises(NutritionScalingError):
        scale_nutrition_to_mass(data)


def test_invalid_food_identity_is_rejected():
    data = nutrition_record()
    data["food_id"] = ""

    with pytest.raises(NutritionScalingError):
        scale_nutrition_to_mass(data)


def test_overflowed_scaled_nutrient_is_rejected():
    data = nutrition_record()
    data["reference_serving"]["calories"] = 1e308

    with pytest.raises(NutritionScalingError):
        scale_nutrition_to_mass(data, mass_g=1e308)
