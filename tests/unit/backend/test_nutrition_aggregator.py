import pytest

from backend.app.modules.nutrition.aggregator import aggregate_nutrition


def test_aggregate_multiple_foods_including_sodium():
    results = [
        {
            "nutrition": {
                "calories": 100.5,
                "protein": 10,
                "fat": 5,
                "carbohydrate": 20,
                "sugar": 2,
                "fiber": 1,
                "sodium": 120.5,
            }
        },
        {
            "nutrition": {
                "calories": 200.0,
                "protein": 20,
                "fat": 10,
                "carbohydrate": 30,
                "sugar": 4,
                "fiber": 2,
                "sodium": 79.5,
            }
        },
    ]

    total = aggregate_nutrition(results)

    assert total == {
        "calories": 300.5,
        "protein": 30.0,
        "fat": 15.0,
        "carbohydrate": 50.0,
        "sugar": 6.0,
        "fiber": 3.0,
        "sodium": 200.0,
    }


def test_aggregator_rejects_missing_required_nutrients():
    nutrition = {
        "calories": 100,
        "protein": 0,
        "fat": 0,
        "carbohydrate": 0,
        "sugar": 0,
        "fiber": 0,
    }

    with pytest.raises(ValueError, match="sodium"):
        aggregate_nutrition([{"nutrition": nutrition}])


def test_aggregate_empty_list():
    assert aggregate_nutrition([]) == {
        "calories": 0,
        "protein": 0,
        "fat": 0,
        "carbohydrate": 0,
        "sugar": 0,
        "fiber": 0,
        "sodium": 0,
    }


@pytest.mark.parametrize(
    "bad_value",
    [-1, True, float("nan"), float("inf"), -float("inf"), "10", None],
)
def test_aggregator_rejects_invalid_nutrient_values(bad_value):
    with pytest.raises(ValueError, match="calories"):
        aggregate_nutrition([{"nutrition": {"calories": bad_value}}])


@pytest.mark.parametrize(
    "bad_result",
    [None, "invalid", {}, {"nutrition": None}],
)
def test_aggregator_rejects_invalid_food_records(bad_result):
    with pytest.raises(ValueError):
        aggregate_nutrition([bad_result])


def test_aggregator_rejects_overflowed_totals():
    nutrition = {
        "calories": 1e308,
        "protein": 0,
        "fat": 0,
        "carbohydrate": 0,
        "sugar": 0,
        "fiber": 0,
        "sodium": 0,
    }

    with pytest.raises(ValueError, match="calories"):
        aggregate_nutrition(
            [
                {"nutrition": nutrition},
                {"nutrition": nutrition},
            ]
        )
