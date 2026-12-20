from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np

from vision_service.modules.food_analysis.inference.types import (
    DetectionBatch,
    Segmentation,
    SegmentationBatch,
    InferenceStageError,
)


# SAM2ImagePredictor.set_image() mutates the predictor's cached image features.
# Keep set_image() and every predict() for one image inside the same critical
# section so another request cannot replace that state between box prompts.
_SAM2_PREDICTOR_LOCK = threading.Lock()


def _normalize_mask(raw_mask: Any, image_shape: tuple[int, int]) -> np.ndarray:
    """Validate one SAM2 mask and resize it once to source-image dimensions."""
    mask = np.asarray(raw_mask)
    if mask.ndim == 3:
        if mask.shape[0] != 1:
            raise InferenceStageError("segmentation", "SAM2 returned multiple masks for one box.")
        mask = mask[0]

    is_boolean_mask = mask.dtype == np.bool_
    is_numeric_mask = np.issubdtype(mask.dtype, np.number)
    if mask.ndim != 2 or not (is_boolean_mask or is_numeric_mask):
        raise InferenceStageError(
            "segmentation",
            "SAM2 returned a mask with an invalid shape or type.",
        )
    if not np.isfinite(mask).all():
        raise InferenceStageError("segmentation", "SAM2 returned a non-finite mask.")
    if mask.dtype != np.bool_ and not np.isin(mask, (0, 1)).all():
        raise InferenceStageError("segmentation", "SAM2 returned non-binary mask values.")

    normalized = np.ascontiguousarray(mask.astype(bool))
    if normalized.shape != image_shape:
        normalized = cv2.resize(
            normalized.astype(np.uint8),
            (image_shape[1], image_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    if normalized.shape != image_shape or not np.any(normalized):
        raise InferenceStageError("segmentation", "SAM2 returned an empty or dimensionally invalid mask.")
    return np.ascontiguousarray(normalized)


def run_segmentation(
    *,
    image: np.ndarray,
    detections: DetectionBatch,
    predictor: Any,
) -> SegmentationBatch:
    """Create one ordered SAM2 mask for each detection, preserving its identity."""
    try:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise InferenceStageError("segmentation", "Source RGB image is invalid.")

        image_shape = image.shape[:2]
        if image_shape != (detections.image_height, detections.image_width):
            raise InferenceStageError("segmentation", "Detection and image dimensions do not match.")

        if not detections.detections:
            return SegmentationBatch(image_shape=image_shape, segmentations=())

        segmentations: list[Segmentation] = []
        detection_ids = tuple(item.detection_id for item in detections.detections)
        if detection_ids != tuple(range(len(detections.detections))):
            raise InferenceStageError("segmentation", "Detection identities are not unique and ordered.")

        with _SAM2_PREDICTOR_LOCK:
            predictor.set_image(image)
            for detection in detections.detections:
                prediction = predictor.predict(
                    box=np.asarray(detection.box, dtype=np.float32),
                    multimask_output=False,
                )
                if not isinstance(prediction, (tuple, list)) or len(prediction) < 1:
                    raise InferenceStageError("segmentation", "SAM2 returned a malformed prediction.")

                mask = _normalize_mask(prediction[0], image_shape)
                segmentations.append(
                    Segmentation(
                        detection_id=detection.detection_id,
                        mask=mask,
                    )
                )

        if len(segmentations) != len(detections.detections):
            raise InferenceStageError("segmentation", "Detection and mask counts do not match.")
        if tuple(item.detection_id for item in segmentations) != detection_ids:
            raise InferenceStageError("segmentation", "SAM2 mask ordering does not match detection ordering.")

        return SegmentationBatch(
            image_shape=image_shape,
            segmentations=tuple(segmentations),
        )
    except InferenceStageError:
        raise
    except Exception as exc:
        raise InferenceStageError("segmentation", "SAM2 segmentation failed.") from exc
