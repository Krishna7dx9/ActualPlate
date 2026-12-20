"""Contracts for data produced and consumed by inference stages."""

from __future__ import annotations

import numpy as np

from vision_service.config import MAX_FOOD_LABEL_LENGTH
from vision_service.modules.food_analysis.numbers import is_finite_number
from vision_service.modules.food_analysis.inference.types import (
    DepthEstimate,
    DetectionBatch,
    InferenceResult,
    InferenceStageError,
    SegmentationBatch,
)


def validate_inference_result(result: InferenceResult) -> None:
    """Validate the internal result before application response construction."""
    if len(result.foods) != len(result.masks):
        raise ValueError("Inference foods and masks must have matching lengths.")

    if result.image_width <= 0 or result.image_height <= 0:
        raise ValueError("Inference image dimensions must be positive.")
    if result.depth_unit != "meters":
        raise ValueError("Inference depth unit must be meters.")

    if result.depth_map is None:
        if result.foods or result.masks:
            raise ValueError("Depth may be omitted only for an empty detection result.")
        return

    if (
        not isinstance(result.depth_map, np.ndarray)
        or result.depth_map.ndim != 2
        or result.depth_map.shape != (result.image_height, result.image_width)
        or not np.issubdtype(result.depth_map.dtype, np.floating)
    ):
        raise ValueError("Inference depth map has an invalid shape or type.")

    # Unknown depth is NaN. Infinity and non-positive finite measurements
    # are never valid production depth values.
    valid_depth = np.isfinite(result.depth_map)
    if (
        not valid_depth.any()
        or np.isinf(result.depth_map).any()
        or np.any(result.depth_map[valid_depth] <= 0)
    ):
        raise ValueError("Inference depth map contains invalid metric depth values.")

    for food, mask in zip(result.foods, result.masks):
        if (
            not isinstance(food.label, str)
            or not food.label.strip()
            or len(food.label.strip()) > MAX_FOOD_LABEL_LENGTH
        ):
            raise ValueError("Inference returned an invalid food label.")
        if not is_finite_number(food.score) or not 0.0 <= float(food.score) <= 1.0:
            raise ValueError("Inference returned an invalid detection score.")
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != np.bool_
            or mask.shape != result.depth_map.shape
        ):
            raise ValueError("Inference returned an invalid food mask.")
        if not np.any(mask):
            raise ValueError("Inference returned an empty food mask.")
        # Keep a food if MoGe has no valid depth within its mask. The response
        # records null depth statistics and the volume estimate becomes unreliable.
        if food.mask_pixels != int(np.count_nonzero(mask)):
            raise ValueError("Inference mask pixel count does not match its mask.")



def validate_detection_batch(
    detections: DetectionBatch,
    image_shape: tuple[int, int],
) -> None:
    """Validate the detection-stage contract before invoking segmentation."""
    if (detections.image_height, detections.image_width) != image_shape:
        raise InferenceStageError(
            "pipeline",
            "Detection dimensions do not match the source image.",
        )

    detection_ids = tuple(item.detection_id for item in detections.detections)
    if detection_ids != tuple(range(len(detections.detections))):
        raise InferenceStageError(
            "pipeline",
            "Detection identities are not unique and ordered.",
        )

    for detection in detections.detections:
        x1, y1, x2, y2 = detection.box
        if (
            not isinstance(detection.label, str)
            or not detection.label.strip()
            or not all(is_finite_number(value) for value in detection.box)
            or not is_finite_number(detection.score)
            or not 0.0 <= float(detection.score) <= 1.0
            or x1 < 0
            or y1 < 0
            or x2 > image_shape[1]
            or y2 > image_shape[0]
            or x2 <= x1
            or y2 <= y1
        ):
            raise InferenceStageError(
                "pipeline",
                "Detection stage returned an invalid detection.",
            )


def validate_stage_pairing(
    detections: DetectionBatch,
    segmentations: SegmentationBatch,
) -> None:
    """Validate mask identity and geometry before invoking depth estimation."""
    if len(detections.detections) != len(segmentations.segmentations):
        raise InferenceStageError(
            "pipeline",
            "Detection and segmentation counts do not match.",
        )

    detection_ids = tuple(item.detection_id for item in detections.detections)
    segmentation_ids = tuple(item.detection_id for item in segmentations.segmentations)
    if detection_ids != segmentation_ids:
        raise InferenceStageError(
            "pipeline",
            "Segmentation identity and ordering do not match detections.",
        )

    expected_shape = (detections.image_height, detections.image_width)
    if segmentations.image_shape != expected_shape:
        raise InferenceStageError(
            "pipeline",
            "Segmentation dimensions do not match the source image.",
        )

    for segmentation in segmentations.segmentations:
        mask = segmentation.mask
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != np.bool_
            or mask.shape != expected_shape
            or not np.any(mask)
        ):
            raise InferenceStageError(
                "pipeline",
                "Segmentation stage returned an invalid mask.",
            )


def validate_depth_estimate(
    depth_estimate: DepthEstimate,
    image_shape: tuple[int, int],
) -> None:
    """Validate depth-stage output before calculating per-food statistics."""
    depth_map = depth_estimate.depth_map
    if (
        not isinstance(depth_map, np.ndarray)
        or depth_map.ndim != 2
        or depth_map.shape != image_shape
        or not np.issubdtype(depth_map.dtype, np.floating)
        or not np.isfinite(depth_map).any()
        or np.isinf(depth_map).any()
        or np.any(depth_map[np.isfinite(depth_map)] <= 0)
    ):
        raise InferenceStageError(
            "pipeline",
            "Depth-estimation stage returned an invalid result.",
        )
