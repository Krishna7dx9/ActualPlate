import base64
import json
import logging
import math
import os
import re

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


SYSTEM_PROMPT = """
You are an expert food scientist analyzing a photo.
Return ONLY a JSON array of objects. Do not include markdown.

Extract exactly four fields:
1. "search_query": The simplest name of the food.
2. "density_g_cm3": Estimated density.
3. "estimated_diameter_cm": The maximum physical width/diameter of the food in cm.
4. "estimated_thickness_cm": The physical height/thickness of the food in cm.

Example Output:
[{"search_query": "bagel", "density_g_cm3": 0.8, "estimated_diameter_cm": 10.0, "estimated_thickness_cm": 4.0}]
"""

load_dotenv()

logger = logging.getLogger(__name__)
client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


class FoodRecognitionError(RuntimeError):
    """Raised when the external food-recognition provider cannot complete a request."""


def _strip_json_fences(text: str) -> str:
    cleaned = re.sub(r"^\`\`\`(?:json)?\s*", "", text.strip())
    return re.sub(r"\s*\`\`\`$", "", cleaned)


def _is_positive_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False

    try:
        numeric_value = float(value)
    except (OverflowError, ValueError):
        return False

    return math.isfinite(numeric_value) and numeric_value > 0


def _validate_items(items: object) -> list[dict]:
    if not isinstance(items, list):
        return []

    valid_items = []

    for item in items:
        if not isinstance(item, dict):
            continue

        query = item.get("search_query")
        density = item.get("density_g_cm3")
        diameter = item.get("estimated_diameter_cm")
        thickness = item.get("estimated_thickness_cm")

        if not isinstance(query, str) or not query.strip():
            continue

        if not _is_positive_finite_number(density):
            continue

        # Missing or invalid dimensions must not cause fabricated defaults.
        # Keep the recognized food, allowing downstream volume estimation to
        # mark its scale as unavailable rather than discarding the food.
        if not _is_positive_finite_number(diameter):
            diameter = None

        if not _is_positive_finite_number(thickness):
            thickness = None

        valid_items.append(
            {
                "search_query": query.strip(),
                "density_g_cm3": float(density),
                "estimated_diameter_cm": (
                    float(diameter) if diameter is not None else None
                ),
                "estimated_thickness_cm": (
                    float(thickness) if thickness is not None else None
                ),
            }
        )

    return valid_items


def detect_food(image_bytes: bytes, media_type: str = "image/jpeg") -> list[dict]:
    """Identify foods from the original image bytes using the configured provider."""
    if not image_bytes:
        raise ValueError("image_bytes must not be empty.")

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    image_data_uri = f"data:{media_type};base64,{image_base64}"

    try:
        response = client.chat.completions.create(
            model="google/gemma-3-27b-it",
            max_tokens=800,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": SYSTEM_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_data_uri},
                        },
                    ],
                }
            ],
        )
    except OpenAIError as exc:
        logger.exception(
            "Food recognition provider request failed",
            extra={"event": "food_recognition_provider_failed"},
        )
        raise FoodRecognitionError(
            "Food recognition service is temporarily unavailable."
        ) from exc

    content = response.choices[0].message.content
    if not content:
        return []

    try:
        parsed_items = json.loads(_strip_json_fences(content))
    except json.JSONDecodeError:
        logger.warning(
            "Food recognition provider returned invalid JSON",
            extra={"event": "food_recognition_invalid_json"},
        )
        return []

    return _validate_items(parsed_items)
