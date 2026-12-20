import asyncio
import threading
from weakref import WeakKeyDictionary

from starlette.concurrency import run_in_threadpool

from vision_service.config import VISION_MAX_CONCURRENT_INFERENCES
from vision_service.modules.food_analysis import serialization, visualization
from vision_service.modules.food_analysis.contracts import (
    is_positive_finite_number,
    validate_detect_response,
    validate_inference_result,
)
from vision_service.modules.food_analysis.inference.pipeline import detect_and_measure
from vision_service.modules.food_analysis.types import (
    DetectResponse,
    DiagnosticDetectResponse,
    InferenceResult,
    ScaleMap,
)
from vision_service.modules.food_analysis.volume_calculator import calculate_food_volume


# Keep one semaphore per running event loop. ASGI normally has one loop per
# worker process; the weak keys also keep TestClient-created loops independent.
# Waiters yield asynchronously instead of occupying Starlette worker threads.
_INFERENCE_CONCURRENCY_LIMIT = VISION_MAX_CONCURRENT_INFERENCES
_INFERENCE_SEMAPHORES = WeakKeyDictionary()
_INFERENCE_SEMAPHORES_LOCK = threading.Lock()


def _get_inference_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    with _INFERENCE_SEMAPHORES_LOCK:
        semaphore = _INFERENCE_SEMAPHORES.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(_INFERENCE_CONCURRENCY_LIMIT)
            _INFERENCE_SEMAPHORES[loop] = semaphore
        return semaphore


def build_detection_response(
    result: InferenceResult,
    parsed_scale_map: ScaleMap,
    include_arrays: bool,
    request_id: str,
) -> DetectResponse | DiagnosticDetectResponse:
    """Build and validate the existing /detect response from inference output."""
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
        }

        if include_arrays:
            mask_payload = serialization.encode_npz(
                serialization.downsample_mask(mask)
            )
        else:
            mask_payload = serialization.encode_mask_png(mask)

        food_record["mask_b64"] = mask_payload

        if thickness_cm is not None and diameter_cm is not None:
            food_record.update(
                calculate_food_volume(
                    depth_map=result.depth_map,
                    mask=mask,
                    bbox=getattr(food, "bbox", None),
                    thickness_cm=thickness_cm,
                    diameter_cm=diameter_cm,
                )
            )
        else:
            food_record.update(
                {
                    "volume_cm3": None,
                    "volume_status": "unreliable",
                    "volume_error": "No scale available or label mismatch",
                }
            )

        foods.append(food_record)

    if result.depth_map is None:
        depth_b64 = None
    else:
        depth_preview = visualization.create_depth_preview(result.depth_map, result.masks)
        depth_b64 = serialization.encode_png_base64(
            depth_preview,
            error_message="Unable to encode depth preview.",
        )

    response = {
        "foods": foods,
        "image_width": result.image_width,
        "image_height": result.image_height,
        "depth_unit": result.depth_unit,
        "request_id": request_id,
        "depth_b64": depth_b64,
    }
    if include_arrays:
        if result.depth_map is None:
            response["depth_map_b64"] = None
        else:
            depth_array = serialization.downsample_depth(result.depth_map)
            response["depth_map_b64"] = serialization.encode_npz(depth_array)

    return validate_detect_response(response, include_arrays=include_arrays)


async def analyze_food_image(
    image_bytes: bytes,
    labels: list[str],
    scale_map: ScaleMap,
    include_arrays: bool,
    request_id: str,
) -> DetectResponse | DiagnosticDetectResponse:
    """Run the application use case while bounding synchronous model execution."""
    async with _get_inference_semaphore():
        inference_result = await run_in_threadpool(
            detect_and_measure,
            image_bytes=image_bytes,
            labels=labels,
        )

    return await run_in_threadpool(
        build_detection_response,
        inference_result,
        scale_map,
        include_arrays,
        request_id,
    )
