import pytest

from backend.app.modules.nutrition.service import (
    InvalidFoodNameError,
    normalize_food_name,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("  Brown   Rice  ", "Brown Rice"),
        ("\tOatmeal\n", "Oatmeal"),
        ("Ｃａｆｅ", "Cafe"),
    ],
)
def test_normalize_food_name_applies_unicode_and_whitespace_normalization(raw, expected):
    assert normalize_food_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "\x00rice", "x" * 121, None, 42])
def test_normalize_food_name_rejects_invalid_input(raw):
    with pytest.raises(InvalidFoodNameError):
        normalize_food_name(raw)


def test_normalize_food_name_preserves_internal_punctuation():
    assert normalize_food_name("mac & cheese (homemade)") == "mac & cheese (homemade)"
