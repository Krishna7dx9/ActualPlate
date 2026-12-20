from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from PIL import Image

from vision_service.config import BOX_THRESHOLD, TEXT_THRESHOLD
from vision_service.modules.food_analysis.inference.types import (
    Detection,
    DetectionBatch,
    InferenceStageError,
)


def _to_numpy(value: Any) -> np.ndarray:
    """Detach model tensors before exposing values to NumPy validation."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def run_detection(
    *,
    image: Image.Image,
    labels: list[str],
    processor: Any,
    model: Any,
    device: torch.device,
) -> DetectionBatch:
    """Run GroundingDINO and return ordered, validated image-space detections."""
    try:
        if not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
            raise InferenceStageError("detection", "Detection labels must be non-empty strings.")

        width, height = image.size
        if width <= 0 or height <= 0:
            raise InferenceStageError("detection", "Source image dimensions are invalid.")

        model_inputs = processor(
            images=image,
            text=". ".join(labels) + ".",
            return_tensors="pt",
        )
        if not isinstance(model_inputs, dict) or "input_ids" not in model_inputs:
            raise InferenceStageError("detection", "GroundingDINO processor output is invalid.")

        model_inputs = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in model_inputs.items()
        }
        model_outputs = model(**model_inputs)
        postprocessed = processor.post_process_grounded_object_detection(
            model_outputs,
            input_ids=model_inputs["input_ids"],
            threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[(height, width)],
        )
        if not isinstance(postprocessed, (list, tuple)) or len(postprocessed) != 1:
            raise InferenceStageError("detection", "GroundingDINO returned an invalid batch.")

        raw = postprocessed[0]
        if not isinstance(raw, dict):
            raise InferenceStageError("detection", "GroundingDINO returned an invalid detection object.")

        boxes = _to_numpy(raw.get("boxes", np.empty((0, 4))))
        scores = _to_numpy(raw.get("scores", np.empty((0,))))
        labels_out = raw.get("text_labels", [])

        if boxes.size == 0:
            boxes = boxes.reshape(0, 4)
        if scores.size == 0:
            scores = scores.reshape(0)
        if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.ndim != 1:
            raise InferenceStageError("detection", "GroundingDINO returned malformed boxes or scores.")
        if not isinstance(labels_out, (list, tuple)):
            raise InferenceStageError("detection", "GroundingDINO returned malformed labels.")
        if not (len(boxes) == len(scores) == len(labels_out)):
            raise InferenceStageError("detection", "Detection box, score and label counts do not match.")

        detections: list[Detection] = []
        for detection_id, (box, score, label) in enumerate(zip(boxes, scores, labels_out)):
            coordinates = tuple(float(value) for value in box)
            score_value = float(score)

            if not all(math.isfinite(value) for value in coordinates):
                raise InferenceStageError("detection", "GroundingDINO returned a non-finite box.")
            x1, y1, x2, y2 = coordinates
            if (
                x1 < 0
                or y1 < 0
                or x2 > width
                or y2 > height
                or x2 <= x1
                or y2 <= y1
            ):
                raise InferenceStageError("detection", "GroundingDINO returned an out-of-bounds box.")
            if not math.isfinite(score_value) or not 0.0 <= score_value <= 1.0:
                raise InferenceStageError("detection", "GroundingDINO returned an invalid confidence score.")
            if not isinstance(label, str) or not label.strip() or not label.isprintable():
                raise InferenceStageError("detection", "GroundingDINO returned an invalid label.")

            detections.append(
                Detection(
                    detection_id=detection_id,
                    label=label.strip(),
                    score=score_value,
                    box=coordinates,
                )
            )

        return DetectionBatch(
            image_width=width,
            image_height=height,
            detections=tuple(detections),
        )
    except InferenceStageError:
        raise
    except Exception as exc:
        raise InferenceStageError("detection", "GroundingDINO inference failed.") from exc
