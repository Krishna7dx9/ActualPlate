"""
Vision inference orchestration.

Runs the full detection pipeline on a single image:

    image + labels
      -> Grounding DINO           (boxes, scores, text labels)
      -> SAM2                     (per-box masks)
      -> MoGe-2                   (metric depth map + focal length)
      -> per-food depth statistics

Returns an InferenceResult: a dataclass that separates JSON-safe
data from the internal arrays required by the volume engine.

No HTTP, no FastAPI, no request handling. That is api.py's job.
"""

from __future__ import annotations

import os
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image

from vision_service.modules.food_analysis.serialization import encode_mask_png
from vision_service.modules.food_analysis.types import FoodDetection, InferenceResult
from vision_service.modules.food_analysis.visualization import (
    visualize_boxes,
    visualize_masks,
    visualize_depth,
)

from vision_service.modules.food_analysis.inference.models import (
    DEVICE,
    get_moge,
    get_grounding_dino,
    get_sam2_predictor,
)


SHOW_VISUALIZATIONS = (
    os.environ.get("SHOW_VISUALIZATIONS", "false").lower() == "true"
)

BOX_THRESHOLD = float(os.environ.get("BOX_THRESHOLD", "0.35"))
TEXT_THRESHOLD = float(os.environ.get("TEXT_THRESHOLD", "0.25"))


def encode_mask_png(mask: np.ndarray) -> str:
    """Encode a segmentation mask and reject incomplete OpenCV output."""
    mask_uint8 = (mask * 255).astype(np.uint8)
    encoded, mask_buffer = cv2.imencode(".png", mask_uint8)
    if (
        not encoded
        or not isinstance(mask_buffer, np.ndarray)
        or mask_buffer.size == 0
    ):
        raise RuntimeError("Unable to encode segmentation mask.")

    return base64.b64encode(mask_buffer).decode("utf-8")


def detect_and_measure(
    image_bytes: bytes,
    labels: list[str],
    focal_px_override: float | None = None,
) -> InferenceResult:
    """
    Run the full inference pipeline on one image.
    """
    if not labels:
        raise ValueError("At least one label is required.")

    processor, grounding_dino = get_grounding_dino()
    sam2_predictor = get_sam2_predictor()
    moge_model = get_moge()

    with Image.open(BytesIO(image_bytes)) as uploaded_image:
        image = uploaded_image.convert("RGB")

    image_np = np.asarray(image).copy()

    # --- Grounding DINO: image + text -> boxes + labels + scores.
    inputs = processor(
        images=image,
        text=". ".join(labels) + ".",
        return_tensors="pt",
    )
    inputs = {
        key: value.to(DEVICE) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = grounding_dino(**inputs)

    detections = processor.post_process_grounded_object_detection(
        outputs,
        input_ids=inputs["input_ids"],
        threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        target_sizes=[image.size[::-1]],
    )[0]

    boxes = detections["boxes"].detach().cpu().numpy()
    scores = detections["scores"].detach().cpu().numpy()
    detected_labels = detections["text_labels"]

    if SHOW_VISUALIZATIONS:
        visualize_boxes(image_np, boxes, detected_labels, scores)

    # --- SAM2: image + boxes -> masks.
    sam2_predictor.set_image(image_np)

    masks = []
    for box in boxes:
        mask_result, _, _ = sam2_predictor.predict(
            box=box,
            multimask_output=False,
        )
        masks.append(np.asarray(mask_result[0], dtype=bool))

    if SHOW_VISUALIZATIONS:
        visualize_masks(image_np, masks, boxes, detected_labels, scores)

    # --- MoGe-2: image -> metric depth map + focal length.
    # Convert image to tensor (BGR -> RGB is already done, just normalize and reshape)
    image_tensor = torch.tensor(image_np / 255.0, dtype=torch.float32, device=DEVICE)
    image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0) # Shape: (1, 3, H, W)

    with torch.no_grad():
        prediction = moge_model.infer(image_tensor)

    depth_map = prediction["depth"].squeeze().cpu().numpy().astype(np.float32)
    
    # Extract focal length from predicted intrinsics
    intrinsics = prediction.get("intrinsics")
    if intrinsics is not None:
        focal_length_px = float(intrinsics[0, 0, 0].item())
    else:
        # Use override if provided, otherwise fallback
        focal_length_px = focal_px_override if focal_px_override else 1000.0

    if depth_map.shape != image_np.shape[:2]:
        depth_map = cv2.resize(
            depth_map,
            (image_np.shape[1], image_np.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    if SHOW_VISUALIZATIONS:
        visualize_depth(depth_map)

    # --- Per-food aggregation: depth stats inside each mask.
    foods: list[FoodDetection] = []

    for label, score, mask, box in zip(detected_labels, scores, masks, boxes):
        if mask.shape != depth_map.shape:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (depth_map.shape[1], depth_map.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        food_depth = depth_map[mask]
        food_depth = food_depth[np.isfinite(food_depth)]

        depth_stats = {
            "min": float(np.min(food_depth)) if len(food_depth) else None,
            "median": float(np.median(food_depth)) if len(food_depth) else None,
            "max": float(np.max(food_depth)) if len(food_depth) else None,
        }

        # A failed mask encoding invalidates the worker's required mask payload.
        mask_b64 = encode_mask_png(mask)

        foods.append(
            FoodDetection(
                label=str(label),
                score=float(score),
                mask_pixels=int(mask.sum()),
                depth_m=depth_stats,
                bbox=box.tolist() if hasattr(box, "tolist") else [float(x) for x in box],
                mask_b64=mask_b64,
            )
        )

    return InferenceResult(
        foods=foods,
        image_width=image.width,
        image_height=image.height,
        focal_length_px=float(focal_length_px),
        depth_unit="meters",
        depth_map=depth_map,
        masks=masks,
    )