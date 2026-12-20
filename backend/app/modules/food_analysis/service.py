import logging
import math

from starlette.concurrency import run_in_threadpool

from backend.app.integrations.vision_service_client import VisionServiceClient
from backend.app.modules.food_analysis.contracts import (
    is_positive_finite_number,
    normalize_food_label,
    optional_positive_finite_number,
)
from backend.app.modules.food_analysis.providers.food_recognition import detect_food
from backend.app.modules.food_analysis.types import ValidatedImage
from backend.app.modules.nutrition.aggregator import aggregate_nutrition
from backend.app.modules.nutrition.nutrition_scaler import (
    NutritionScalingError,
    scale_nutrition_to_mass,
)
from backend.app.modules.nutrition.providers.fatsecret_client import (
    FatSecretError,
    search_food,
)


logger = logging.getLogger(__name__)
vision_service_client = VisionServiceClient()


def recognize_foods(image: ValidatedImage):
    """Identify food items using the food recognition integration."""
    return detect_food(image.content, media_type=image.media_type)


def build_scale_map(detected_foods: list) -> dict:
    """Preserve each valid Gemma estimate; unavailable dimensions remain null."""
    if not isinstance(detected_foods, list):
        raise ValueError("Food recognition output must be a list.")

    scale_map = {}
    for food in detected_foods:
        if not isinstance(food, dict):
            raise ValueError("Food recognition returned an invalid food record.")

        label = normalize_food_label(food.get("search_query"))
        if label is None:
            raise ValueError("Food recognition returned an invalid food label.")

        scale_map[label.lower()] = {
            "thickness": optional_positive_finite_number(
                food.get("estimated_thickness_cm")
            ),
            "diameter": optional_positive_finite_number(
                food.get("estimated_diameter_cm")
            ),
        }

    return scale_map


def detect_geometry(
    image_bytes: bytes,
    detected_foods: list,
    media_type: str,
    *,
    validate_mask_payloads: bool = True,
) -> dict:
    """Request detection, segmentation, depth and volume from Vision Service."""
    scale_map = build_scale_map(detected_foods)
    labels = [food["search_query"].strip() for food in detected_foods]

    return vision_service_client.detect(
        image_bytes=image_bytes,
        labels=labels,
        media_type=media_type,
        scale_map=scale_map,
        validate_mask_payloads=validate_mask_payloads,
    )


def merge_volumes(foods_data: list) -> dict:
    """Aggregate only positive finite volumes for valid food labels."""
    if not isinstance(foods_data, list):
        return {}

    volumes_by_label = {}
    for item in foods_data:
        if not isinstance(item, dict):
            continue

        label = normalize_food_label(item.get("label"))
        volume = item.get("volume_cm3")
        if (
            label is None
            or item.get("volume_status") != "valid"
            or not is_positive_finite_number(volume)
        ):
            continue

        volumes_by_label.setdefault(label.lower(), []).append(float(volume))

    merged = {}
    for label, volumes in volumes_by_label.items():
        try:
            total = math.fsum(volumes)
        except OverflowError:
            logger.warning(
                "Food volume aggregation overflowed",
                extra={"event": "food_volume_aggregation_invalid"},
            )
            continue

        if is_positive_finite_number(total):
            merged[label] = total

    return merged


def build_nutrition_results(
    detected_foods: list,
    foods_data: list,
) -> list:
    """Convert valid estimated food volumes and densities into nutrition results."""
    merged = merge_volumes(foods_data)
    nutrition_results = []

    for item in detected_foods:
        if not isinstance(item, dict):
            continue

        query = normalize_food_label(item.get("search_query"))
        density = item.get("density_g_cm3")
        if query is None or not is_positive_finite_number(density):
            logger.warning(
                "Skipping nutrition calculation with invalid food measurements",
                extra={"event": "food_mass_inputs_invalid"},
            )
            continue

        matched_volume = merged.get(query.lower())
        if matched_volume is None:
            continue

        mass = matched_volume * float(density)
        if not is_positive_finite_number(mass):
            logger.warning(
                "Skipping nutrition calculation with invalid estimated mass",
                extra={"event": "food_mass_invalid"},
            )
            continue

        try:
            data = search_food(query)

            if isinstance(data, dict) and "error" not in data:
                try:
                    formatted = scale_nutrition_to_mass(data, mass_g=mass)
                except NutritionScalingError:
                    logger.warning(
                        "Nutrition scaling rejected invalid provider data",
                        extra={"event": "nutrition_scaling_failed"},
                    )
                    continue

                # Only validated nutrition records may reach meal aggregation.
                nutrition_results.append(formatted)

        except FatSecretError as exc:
            # Keep partial nutrition results, but preserve the provider failure
            # category in structured logs rather than hiding it as a generic error.
            logger.warning(
                "FatSecret nutrition enrichment failed for a detected food",
                extra={
                    "event": "nutrition_enrichment_failed",
                    "provider_error_code": exc.code,
                    "provider_http_status": exc.http_status,
                    "provider_code": exc.provider_code,
                },
            )
        except Exception:
            # Unexpected application errors remain visible in server logs.
            logger.exception(
                "Nutrition enrichment failed for a detected food",
                extra={"event": "nutrition_enrichment_failed"},
            )

    return nutrition_results


def build_response(
    detected_foods: list,
    foods_data: list,
    nutrition_results: list,
    *,
    strip_masks: bool = False,
) -> dict:
    """Construct the food-analysis response and enforce its normal mask contract."""
    if not isinstance(foods_data, list):
        raise ValueError("Vision Service foods must be a list.")

    for item in foods_data:
        if not isinstance(item, dict) or normalize_food_label(item.get("label")) is None:
            raise ValueError("Vision Service returned an invalid food record.")

        if not strip_masks:
            mask_b64 = item.get("mask_b64")
            if not isinstance(mask_b64, str) or not mask_b64.strip():
                raise ValueError("Vision Service response is missing a food mask.")

    if strip_masks:
        geometry = []
        for item in foods_data:
            clean_item = item.copy()
            clean_item.pop("mask_b64", None)
            geometry.append(clean_item)
    else:
        geometry = foods_data

    return {
        "foods": nutrition_results,
        "geometry": geometry,
        "vlm_output": detected_foods,
        "total_detected": len(foods_data),
        "total_nutrition": aggregate_nutrition(nutrition_results),
    }


async def process_image(image: ValidatedImage) -> dict:
    """Run food analysis without blocking the ASGI event loop."""
    detected_foods = await run_in_threadpool(recognize_foods, image)

    if not detected_foods:
        return {"error": "Food not detected"}

    detections = await run_in_threadpool(
        detect_geometry,
        image.content,
        detected_foods,
        image.media_type,
    )
    foods_data = detections.get("foods", [])

    nutrition_results = await run_in_threadpool(
        build_nutrition_results,
        detected_foods,
        foods_data,
    )

    return build_response(
        detected_foods,
        foods_data,
        nutrition_results,
    )
