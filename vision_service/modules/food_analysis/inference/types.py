from dataclasses import dataclass, field

import numpy as np

from vision_service.modules.food_analysis.domain import FoodDepthStatistics


class InferenceStageError(RuntimeError):
    """A model stage failed or returned data outside its declared contract."""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"{stage}: {message}")


@dataclass(frozen=True)
class Detection:
    """One ordered GroundingDINO detection and its stable pipeline identity."""

    detection_id: int
    label: str
    score: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class DetectionBatch:
    """GroundingDINO output in source-image coordinates."""

    image_width: int
    image_height: int
    detections: tuple[Detection, ...]


@dataclass(frozen=True)
class Segmentation:
    """One SAM2 mask tied to the detection that produced its prompt box."""

    detection_id: int
    mask: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class SegmentationBatch:
    """SAM2 output with the exact source-image dimensions of every mask."""

    image_shape: tuple[int, int]
    segmentations: tuple[Segmentation, ...]


@dataclass(frozen=True)
class DepthEstimate:
    """Validated MoGe-2 metric depth map in source-image coordinates."""

    depth_map: np.ndarray = field(repr=False, compare=False)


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
    """Validated inference output, including arrays for application processing.

    A missing depth map is valid only for an empty detection result.
    """

    foods: list[FoodDetection]
    image_width: int
    image_height: int
    depth_unit: str
    depth_map: np.ndarray | None = field(repr=False)
    masks: list[np.ndarray] = field(repr=False)

    def json_fields(self) -> dict:
        """Expose scalar inference metadata without materializing raw arrays."""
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
