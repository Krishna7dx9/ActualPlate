import logging
import os
import tempfile
from contextlib import contextmanager
from typing import Iterator

from backend.app.modules.nutrition.providers.fatsecret_client import search_food
from backend.app.modules.nutrition.formatter import format_nutrition_response
from backend.app.modules.nutrition.aggregator import aggregate_nutrition
from backend.app.modules.food_analysis.providers.food_recognition import detect_food
from backend.app.modules.food_analysis.types import ValidatedImage
from backend.app.integrations.vision_service_client import VisionServiceClient


logger = logging.getLogger(__name__)
vision_service_client = VisionServiceClient()


@contextmanager
def temporary_image(image: ValidatedImage) -> Iterator[str]:
    """Write a validated image to a temporary file using its real extension."""
    image_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=image.extension,
        ) as temp:
            temp.write(image.content)
            image_path = temp.name

        yield image_path

    finally:
        if image_path and os.path.exists(image_path):
            os.remove(image_path)


def recognize_foods(image: ValidatedImage):
    """Identify food items using the food recognition integration."""
    return detect_food(image.content, media_type=image.media_type)


def build_scale_map(detected_foods: list) -> dict:
    """Build individual scale estimates for every recognized food."""
    return {
        food["search_query"].strip().lower(): {
            "thickness": food.get("estimated_thickness_cm"),
            "diameter": food.get("estimated_diameter_cm"),
        }
        for food in detected_foods
    }


def detect_geometry(
    image_path: str,
    detected_foods: list,
    media_type: str,
) -> dict:
    """Request detection, segmentation, depth and volume from Vision Service."""
    scale_map = build_scale_map(detected_foods)

    return vision_service_client.detect(
        image_path=image_path,
        labels=[item["search_query"] for item in detected_foods],
        media_type=media_type,
        scale_map=scale_map,
    )


def merge_volumes(foods_data: list) -> dict:
    """Aggregate volumes belonging to the same food label."""
    merged = {}

    for item in foods_data:
        label = item.get("label", "").strip().lower()
        volume = item.get("volume_cm3", 0.0)

        if label and volume:
            merged[label] = merged.get(label, 0) + volume

    return merged


def build_nutrition_results(
    detected_foods: list,
    foods_data: list,
) -> list:
    """Convert estimated food volumes into nutritional results."""
    merged = merge_volumes(foods_data)
    nutrition_results = []

    for item in detected_foods:
        query = item["search_query"]
        density = item["density_g_cm3"]
        matched_volume = merged.get(query.strip().lower())

        if matched_volume:
            mass = matched_volume * density

            try:
                data = search_food(query)

                if "error" not in data:
                    nutrition_results.append(
                        format_nutrition_response(data, mass)
                    )

            except Exception:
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
    """Construct the existing public food-analysis response."""
    geometry = foods_data

    if strip_masks:
        geometry = []

        for item in foods_data:
            clean_item = item.copy()
            clean_item.pop("mask_b64", None)
            geometry.append(clean_item)

    return {
        "foods": nutrition_results,
        "geometry": geometry,
        "vlm_output": detected_foods,
        "total_detected": len(foods_data),
        "total_nutrition": aggregate_nutrition(nutrition_results),
    }


async def process_image(image: ValidatedImage):
    """Run the complete non-streaming food-analysis use case."""
    with temporary_image(image) as image_path:
        detected_foods = recognize_foods(image)

        if not detected_foods:
            return {"error": "Food not detected"}

        detections = detect_geometry(
            image_path,
            detected_foods,
            image.media_type,
        )
        foods_data = detections.get("foods", [])

        nutrition_results = build_nutrition_results(
            detected_foods,
            foods_data,
        )

        return build_response(
            detected_foods,
            foods_data,
            nutrition_results,
        )
