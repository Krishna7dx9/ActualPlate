from dataclasses import dataclass, field

import numpy as np


@dataclass
class FoodDetection:
    """One numerical food detection assembled by the inference pipeline."""

    label: str
    score: float
    mask_pixels: int
    depth_m: dict[str, float | None]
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


ScaleMap = dict[str, dict[str, float | None]]
