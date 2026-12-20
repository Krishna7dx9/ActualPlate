"""Coordinate the model-specific inference stages for one RGB image."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import torch
from PIL import Image

from vision_service.config import SHOW_VISUALIZATIONS
from vision_service.modules.food_analysis.contracts import (
    is_finite_number,
    validate_inference_result,
)
from vision_service.modules.food_analysis.inference.models import (
    ModelInitializationError,
    ensure_models_loaded,
)
from vision_service.modules.food_analysis.inference.stages.depth_estimation import (
    estimate_depth,
)
from vision_service.modules.food_analysis.inference.stages.detection import (
    run_detection,
)
from vision_service.modules.food_analysis.inference.stages.segmentation import (
    run_segmentation,
)
from vision_service.modules.food_analysis.inference.types import (
    DepthEstimate,
    DetectionBatch,
    InferenceStageError,
    SegmentationBatch,
)
from vision_service.modules.food_analysis.serialization import encode_mask_png
from vision_service.modules.food_analysis.types import FoodDetection, InferenceResult
from vision_service.modules.food_analysis.visualization import (
    visualize_boxes,
    visualize_depth,
    visualize_masks,
)


def _validate_detection_batch(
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


def _validate_stage_pairing(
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


def _validate_depth_estimate(
    depth_estimate: DepthEstimate,
    image_shape: tuple[int, int],
) -> None:
    """Validate depth-stage output before calculating per-food statistics."""
    depth_map = depth_estimate.depth_map
    if (
        not isinstance(depth_map, np.ndarray)
        or depth_map.ndim != 2
        or depth_map.shape != image_shape
        or not np.issubdtype(depth_map.dtype, np.number)
        or not np.isfinite(depth_map).any()
        or np.isinf(depth_map).any()
        or np.any(depth_map[np.isfinite(depth_map)] <= 0)
    ):
        raise InferenceStageError(
            "pipeline",
            "Depth-estimation stage returned an invalid result.",
        )


@torch.inference_mode()
def detect_and_measure(
    image_bytes: bytes,
    labels: list[str],
) -> InferenceResult:
    """Run detection, segmentation and depth stages and assemble their result."""
    if not labels:
        raise InferenceStageError("input", "At least one food label is required.")

    try:
        with BytesIO(image_bytes) as image_buffer:
            with Image.open(image_buffer) as uploaded_image:
                image = uploaded_image.convert("RGB")
    except Exception as exc:
        raise InferenceStageError("input", "Unable to decode the source image.") from exc

    try:
        image_np = np.asarray(image, dtype=np.uint8).copy()
        image_height, image_width = image_np.shape[:2]

        # The lifecycle manager publishes one complete, process-scoped bundle.
        model_bundle = ensure_models_loaded()

        detections = run_detection(
            image=image,
            labels=labels,
            processor=model_bundle.processor,
            model=model_bundle.grounding_dino,
            device=model_bundle.device,
        )
        _validate_detection_batch(detections, (image_height, image_width))

        if SHOW_VISUALIZATIONS:
            boxes = np.asarray(
                [item.box for item in detections.detections],
                dtype=np.float32,
            ).reshape(-1, 4)
            scores = np.asarray(
                [item.score for item in detections.detections],
                dtype=np.float32,
            )
            detected_labels = [item.label for item in detections.detections]
            visualize_boxes(image_np, boxes, detected_labels, scores)

        # A valid empty detection batch is a no-food outcome. SAM2 and MoGe-2
        # provide no useful per-food result in this case, so neither is run.
        if not detections.detections:
            result = InferenceResult(
                foods=[],
                image_width=image_width,
                image_height=image_height,
                depth_unit="meters",
                depth_map=None,
                masks=[],
            )
            validate_inference_result(result)
            return result

        segmentations = run_segmentation(
            image=image_np,
            detections=detections,
            predictor=model_bundle.sam2_predictor,
        )
        _validate_stage_pairing(detections, segmentations)

        if SHOW_VISUALIZATIONS:
            visualize_masks(
                image_np,
                [item.mask for item in segmentations.segmentations],
                np.asarray([item.box for item in detections.detections]),
                [item.label for item in detections.detections],
                np.asarray([item.score for item in detections.detections]),
            )

        depth_estimate = estimate_depth(
            image=image_np,
            model=model_bundle.moge_model,
            device=model_bundle.device,
        )
        _validate_depth_estimate(depth_estimate, (image_height, image_width))
        depth_map = depth_estimate.depth_map

        foods: list[FoodDetection] = []
        masks: list[np.ndarray] = []

        for detection, segmentation in zip(
            detections.detections,
            segmentations.segmentations,
        ):
            mask = segmentation.mask
            if mask.shape != depth_map.shape:
                raise InferenceStageError(
                    "pipeline",
                    "A segmentation mask does not match the depth-map dimensions.",
                )
            if not np.any(mask):
                raise InferenceStageError(
                    "pipeline",
                    "A segmentation mask is empty.",
                )

            # The exact mask used for statistics and encoding is the one
            # retained in InferenceResult; no second resize or replacement is
            # performed after this point.
            # Keep detections even when MoGe has no valid depth inside
            # one food mask. The response exposes null depth statistics and
            # the volume calculator marks that food as unreliable; it must
            # not abort analysis for other detected foods.
            food_depth = depth_map[mask]
            food_depth = food_depth[np.isfinite(food_depth)]
            if food_depth.size == 0:
                depth_stats = {
                    "min": None,
                    "median": None,
                    "max": None,
                }
            else:
                depth_stats = {
                    "min": float(np.min(food_depth)),
                    "median": float(np.median(food_depth)),
                    "max": float(np.max(food_depth)),
                }
            foods.append(
                FoodDetection(
                    label=detection.label,
                    score=detection.score,
                    mask_pixels=int(np.count_nonzero(mask)),
                    depth_m=depth_stats,
                    bbox=[float(value) for value in detection.box],
                    mask_b64=encode_mask_png(mask),
                )
            )
            masks.append(mask)

        if SHOW_VISUALIZATIONS:
            visualize_depth(depth_map)

        result = InferenceResult(
            foods=foods,
            image_width=image_width,
            image_height=image_height,
            depth_unit="meters",
            depth_map=depth_map,
            masks=masks,
        )
        validate_inference_result(result)
        return result
    except (ModelInitializationError, InferenceStageError):
        raise
    except Exception as exc:
        raise InferenceStageError("pipeline", "Inference pipeline could not complete.") from exc
    finally:
        image.close()
