"""Shared finite-number validation for Vision Service food analysis."""

from __future__ import annotations

import math

import numpy as np


def is_finite_number(value: object) -> bool:
    """Accept finite Python/NumPy numeric scalars while excluding booleans."""
    if not isinstance(value, (int, float, np.number)) or isinstance(
        value, (bool, np.bool_)
    ):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def is_positive_finite_number(value: object) -> bool:
    """Accept positive finite numeric values while excluding booleans."""
    return is_finite_number(value) and float(value) > 0
