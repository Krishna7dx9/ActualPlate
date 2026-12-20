"""Coordinate the model-specific inference stages for one RGB image."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import torch
from PIL import Image

from vision_service.config import SHOW_VISUALIZATIONS
from vision_service.modules.food_analysis.contracts import validate_inference_result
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
from vision_service.modules.food_analysis.inference.types import InferenceStageError
from vision_service.modules.food_analysis.serialization import encode_mask_png
from vision_service.modules.food_analysis.types import FoodDetection, InferenceResult
from vision_service.modules.food_analysis.visualization import (
    visualize_boxes,
    visualize_depth,
    visualize_masks,
)


def _validate_stage_pairing(detections, segmentations) -> None:
    """Reject count or identity drift before masks are paired with detections."""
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


@torch.inference_mode()
def detect_and_measure(
    image_bytes: bytes,
    labels: list[str],
    focal_px_override: float | None = None,
) -> InferenceResult:
    """Run detection, segmentation and depth stages and assemble their result."""
    if not labels:
        raise InferenceStageError("input", "At least one food label is required.")

    try:
        with Image.open(BytesIO(image_bytes)) as uploaded_image:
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
                focal_length_px=focal_px_override,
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
            focal_px_override=focal_px_override,
        )
        depth_map = depth_estimate.depth_map

        if depth_map.shape != (image_height, image_width):
            raise InferenceStageError(
                "pipeline",
                "Depth estimation dimensions do not match the source image.",
            )
        if segmentations.image_shape != depth_map.shape:
            raise InferenceStageError(
                "pipeline",
                "Segmentation and depth dimensions do not match.",
            )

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
            food_depth = depth_map[mask]
            if food_depth.size == 0 or not np.isfinite(food_depth).all():
                raise InferenceStageError(
                    "pipeline",
                    "A food mask selected invalid depth values.",
                )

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
            focal_length_px=depth_estimate.focal_length_px,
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
