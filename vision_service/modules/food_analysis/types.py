"""Application and HTTP response types for food analysis."""

from typing import Literal, TypedDict

from vision_service.modules.food_analysis.domain import FoodDepthStatistics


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
