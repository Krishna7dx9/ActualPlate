"""Coordinate the model-specific inference stages for one RGB image."""

from __future__ import annotations

from io import BytesIO
import logging
import time
from collections.abc import Callable

import numpy as np
import torch
from PIL import Image

from vision_service.modules.food_analysis.inference.contracts import (
    validate_depth_estimate,
    validate_detection_batch,
    validate_inference_result,
    validate_stage_pairing,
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
    FoodDetection,
    InferenceResult,
    InferenceStageError,
)


logger = logging.getLogger(__name__)


def _run_timed_stage(stage_name: str, operation: Callable[[], object]):
    """Execute and time one inference stage without logging user data."""
    started_at = time.perf_counter()
    logger.info(
        "Vision inference stage started",
        extra={
            "event": "vision_inference_stage_started",
            "category": "inference_stage",
            "inference_stage": stage_name,
        },
    )
    try:
        result = operation()
    except Exception as exc:
        logger.error(
            "Vision inference stage failed",
            extra={
                "event": "vision_inference_stage_failed",
                "category": "inference_stage",
                "inference_stage": stage_name,
                "duration_ms": round((time.perf_counter() - started_at) * 1000, 2),
                "exception_type": type(exc).__name__,
            },
        )
        raise

    logger.info(
        "Vision inference stage completed",
        extra={
            "event": "vision_inference_stage_completed",
            "category": "inference_stage",
            "inference_stage": stage_name,
            "duration_ms": round((time.perf_counter() - started_at) * 1000, 2),
        },
    )
    return result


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

        def detection_operation():
            batch = run_detection(
                image=image,
                labels=labels,
                processor=model_bundle.processor,
                model=model_bundle.grounding_dino,
                device=model_bundle.device,
            )
            validate_detection_batch(batch, (image_height, image_width))
            return batch

        detections = _run_timed_stage("detection", detection_operation)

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

        def segmentation_operation():
            batch = run_segmentation(
                image=image_np,
                detections=detections,
                predictor=model_bundle.sam2_predictor,
            )
            validate_stage_pairing(detections, batch)
            return batch

        segmentations = _run_timed_stage("segmentation", segmentation_operation)

        def depth_operation():
            estimate = estimate_depth(
                image=image_np,
                model=model_bundle.moge_model,
                device=model_bundle.device,
            )
            validate_depth_estimate(estimate, (image_height, image_width))
            return estimate

        depth_estimate = _run_timed_stage("depth_estimation", depth_operation)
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
                )
            )
            masks.append(mask)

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
