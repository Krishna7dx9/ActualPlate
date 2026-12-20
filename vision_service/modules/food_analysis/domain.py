"""Shared food-analysis value types used across application and inference layers."""

from typing import TypedDict


class FoodDepthStatistics(TypedDict):
    """Per-food raw metric-depth statistics in meters."""

    min: float | None
    median: float | None
    max: float | None


ScaleMap = dict[str, dict[str, float | None]]
