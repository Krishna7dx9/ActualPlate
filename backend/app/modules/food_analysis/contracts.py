import math


MAX_FOOD_LABEL_LENGTH = 100


def normalize_food_label(value: object) -> str | None:
    """Return a safe food label for comma-delimited Vision requests."""
    if not isinstance(value, str):
        return None

    label = value.strip()
    if (
        not label
        or len(label) > MAX_FOOD_LABEL_LENGTH
        or "," in label
        or not label.isprintable()
    ):
        return None

    return label


def is_positive_finite_number(value: object) -> bool:
    """Accept real positive finite numbers, excluding booleans."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False

    try:
        return math.isfinite(value) and value > 0
    except (OverflowError, TypeError, ValueError):
        return False


def optional_positive_finite_number(value: object) -> float | None:
    """Normalize a valid estimate, otherwise represent it as unavailable."""
    if not is_positive_finite_number(value):
        return None

    try:
        return float(value)
    except (OverflowError, TypeError, ValueError):
        return None
