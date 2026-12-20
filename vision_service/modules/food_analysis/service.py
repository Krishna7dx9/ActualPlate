import logging
import threading

import numpy as np
from starlette.concurrency import run_in_threadpool

from vision_service.modules.food_analysis import serialization, visualization
from vision_service.modules.food_analysis.contracts import (
    MAX_FOOD_LABEL_LENGTH,
    is_positive_finite_number,
    validate_inference_result,
)
from vision_service.modules.food_analysis.inference.pipeline import detect_and_measure
from vision_service.modules.food_analysis.types import InferenceResult, ScaleMap


logger = logging.getLogger(__name__)
_INFERENCE_LOCK = threading.Lock()


def _run_inference_serially(
    image_bytes: bytes,
    labels: list[str],
    focal_px_override: float | None,
) -> InferenceResult:
    """Serialize GPU access while executing synchronous inference off the event loop."""
    with _INFERENCE_LOCK:
        return detect_and_measure(
            image_bytes=image_bytes,
            labels=labels,
            focal_px_override=focal_px_override,
        )


def build_detection_response(
    result: InferenceResult,
    parsed_scale_map: ScaleMap,
    include_arrays: bool,
    request_id: str,
) -> dict:
    """Build the existing /detect response from a validated inference result."""
    validate_inference_result(result)
    foods = []

    for food, mask in zip(result.foods, result.masks):
        food_label_lower = food.label.strip().lower()
        food_scale = {}

        if food_label_lower in parsed_scale_map:
            food_scale = parsed_scale_map[food_label_lower]
        else:
            aliases = {
                "corn": "corn on the cob",
                "nuggets": "chicken nugget",
                "fries": "french fries",
            }
            alias_target = aliases.get(food_label_lower, food_label_lower)
            if alias_target in parsed_scale_map:
                food_scale = parsed_scale_map[alias_target]
            else:
                possible_matches = [
                    key for key in parsed_scale_map
                    if food_label_lower in key or key in food_label_lower
                ]
                if len(possible_matches) == 1:
                    food_scale = parsed_scale_map[possible_matches[0]]

        thickness_cm = food_scale.get("thickness")
        diameter_cm = food_scale.get("diameter")
        if not is_positive_finite_number(thickness_cm):
            thickness_cm = None
        if not is_positive_finite_number(diameter_cm):
            diameter_cm = None

        food_record = {
            "label": food.label,
            "score": food.score,
            "mask_pixels": food.mask_pixels,
            "depth_m": food.depth_m,
            "bbox": getattr(food, "bbox", None),
            "mask_b64": getattr(food, "mask_b64", None),
        }

        # Preserve the active production calculation unchanged in this
        # structural branch. Its extraction to volume_calculator.py belongs
        # to the dedicated volume-calculation branch.
        if thickness_cm is not None and diameter_cm is not None:
            food_depth = result.depth_map[mask]
            finite_food_depth = food_depth[np.isfinite(food_depth)]
            bbox = getattr(food, "bbox", None)
            bbox_is_valid = (
                isinstance(bbox, (list, tuple, np.ndarray))
                and len(bbox) == 4
                and all(
                    isinstance(value, (int, float, np.number))
                    and not isinstance(value, (bool, np.bool_))
                    and np.isfinite(float(value))
                    and float(value) >= 0
                    for value in bbox
                )
                and float(bbox[2]) > float(bbox[0])
                and float(bbox[3]) > float(bbox[1])
            )

            if len(finite_food_depth) > 0 and bbox_is_valid:
                min_depth = float(np.min(finite_food_depth))
                max_depth = float(np.max(finite_food_depth))
                if max_depth > min_depth:
                    normalized = (max_depth - result.depth_map) / (max_depth - min_depth)
                    normalized = np.clip(normalized, 0, 1)
                    normalized = np.where(np.isfinite(normalized), normalized, 0.0)
                else:
                    normalized = np.zeros_like(result.depth_map)

                real_height = normalized * float(thickness_cm)
                bbox_width_px = float(bbox[2]) - float(bbox[0])
                cm_per_px = float(diameter_cm) / bbox_width_px
                pixel_area_cm2 = cm_per_px ** 2
                volume_cm3 = float(np.sum(real_height[mask]) * pixel_area_cm2)

                if (
                    is_positive_finite_number(volume_cm3)
                    and is_positive_finite_number(cm_per_px)
                ):
                    food_record["volume_cm3"] = volume_cm3
                    food_record["volume_status"] = "valid"
                    food_record["scale_factor_applied"] = cm_per_px
                else:
                    food_record["volume_cm3"] = None
                    food_record["volume_status"] = "unreliable"
                    food_record["volume_error"] = "Calculated volume is not positive and finite"
            else:
                food_record["volume_cm3"] = None
                food_record["volume_status"] = "unreliable"
                food_record["volume_error"] = "Insufficient finite depth or invalid bounding box"
        else:
            food_record["volume_cm3"] = None
            food_record["volume_status"] = "unreliable"
            food_record["volume_error"] = "No scale available or label mismatch"

        if include_arrays:
            mask_array = serialization.downsample_u8(np.asarray(mask, dtype=np.uint8))
            food_record["mask_b64"] = serialization.encode_npz(mask_array)
        foods.append(food_record)

    depth_preview = visualization.create_depth_preview(result.depth_map, result.masks)
    depth_b64 = serialization.encode_png_base64(
        depth_preview,
        error_message="Unable to encode depth preview.",
    )

    response = {
        "foods": foods,
        "image_width": result.image_width,
        "image_height": result.image_height,
        "focal_length_px": result.focal_length_px,
        "depth_unit": result.depth_unit,
        "request_id": request_id,
        "depth_b64": depth_b64,
    }
    if include_arrays:
        depth_array = serialization.downsample_f32(
            np.asarray(result.depth_map, dtype=np.float32)
        )
        response["depth_map_b64"] = serialization.encode_npz(depth_array)
    return response


async def analyze_food_image(
    image_bytes: bytes,
    labels: list[str],
    focal_px_override: float | None,
    scale_map: ScaleMap,
    include_arrays: bool,
    request_id: str,
) -> dict:
    """Execute the food-analysis application use case."""
    inference_result = await run_in_threadpool(
        _run_inference_serially,
        image_bytes,
        labels,
        focal_px_override,
    )
    return await run_in_threadpool(
        build_detection_response,
        inference_result,
        scale_map,
        include_arrays,
        request_id,
    )
