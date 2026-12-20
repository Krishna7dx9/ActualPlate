from dataclasses import dataclass, field
from typing import Literal, TypedDict

import numpy as np


class FoodDepthStatistics(TypedDict):
    """Per-food raw metric-depth statistics in meters."""

    min: float | None
    median: float | None
    max: float | None


@dataclass
class FoodDetection:
    """One numerical food detection assembled by the inference pipeline."""

    label: str
    score: float
    mask_pixels: int
    depth_m: FoodDepthStatistics
    bbox: list[float] | None = None


@dataclass
class InferenceResult:
    """Inference output, including raw arrays for downstream processing.

    A missing depth map is valid only when detection returned no food items.
    This avoids fabricating a depth map when downstream model stages are
    intentionally skipped for an empty detection batch.
    """

    foods: list[FoodDetection]
    image_width: int
    image_height: int
    depth_unit: str
    depth_map: np.ndarray | None = field(repr=False)
    masks: list[np.ndarray] = field(repr=False)

    def json_fields(self) -> dict:
        return {
            "foods": [
                {
                    "label": food.label,
                    "score": food.score,
                    "mask_pixels": food.mask_pixels,
                    "depth_m": food.depth_m,
                    "bbox": food.bbox,
                }
                for food in self.foods
            ],
            "image_width": self.image_width,
            "image_height": self.image_height,
            "depth_unit": self.depth_unit,
        }


VolumeStatus = Literal["valid", "unreliable"]


class FoodResponse(TypedDict):
    """One serialized food record returned by POST /detect."""

    label: str
    score: float
    mask_pixels: int
    depth_m: FoodDepthStatistics
    bbox: list[float] | None
    mask_b64: str
    volume_cm3: float | None
    volume_status: VolumeStatus


class FoodResponseWithMeasurements(FoodResponse, total=False):
    """Conditional volume metadata for valid and unreliable estimates."""

    scale_factor_applied: float
    volume_error: str


class DetectResponse(TypedDict):
    """Stable successful response from the normal POST /detect endpoint."""

    foods: list[FoodResponseWithMeasurements]
    image_width: int
    image_height: int
    depth_unit: Literal["meters"]
    request_id: str
    depth_b64: str | None


class DiagnosticDetectResponse(DetectResponse, total=False):
    """Response extension used only when include_arrays=true."""

    depth_map_b64: str | None


class ErrorResponse(TypedDict):
    """Stable FastAPI error body; request correlation is in X-Request-ID."""

    detail: str


ScaleMap = dict[str, dict[str, float | None]]
