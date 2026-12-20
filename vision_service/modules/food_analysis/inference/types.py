from dataclasses import dataclass, field

import numpy as np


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
    """Validated MoGe-2 depth and focal-length output."""

    depth_map: np.ndarray = field(repr=False, compare=False)
    focal_length_px: float
