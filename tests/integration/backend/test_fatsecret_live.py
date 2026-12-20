"""Opt-in FatSecret live verification through the ActualPlate backend.

Run manually with FATSECRET_LIVE_TESTS=1 and real FatSecret credentials.
The food-recognition and vision boundaries are stubbed so this test isolates
the real FatSecret OAuth/API path without requiring a GPU worker.
"""

import base64
import importlib
import math
import os
from io import BytesIO

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from PIL import Image


@pytest.mark.integration
def test_live_fatsecret_flow_through_actualplate_upload_route(monkeypatch):
    load_dotenv()

    if os.getenv("FATSECRET_LIVE_TESTS") != "1":
        pytest.skip("Set FATSECRET_LIVE_TESTS=1 to enable live provider requests.")

    missing_credentials = [
        name
        for name in ("FATSECRET_CLIENT_ID", "FATSECRET_CLIENT_SECRET")
        if not os.getenv(name, "").strip()
    ]
    if missing_credentials:
        pytest.fail(
            "Live FatSecret verification requires: "
            + ", ".join(missing_credentials)
            + ". Configure them locally; do not commit credential values."
        )

    # The backend constructs its vision client at import time. This test
    # replaces the vision boundary, so a non-secret placeholder is sufficient.
    if not os.getenv("VISION_API_TOKEN", "").strip():
        monkeypatch.setenv("VISION_API_TOKEN", "unused-fatsecret-integration-test")
    if not os.getenv("OPENROUTER_API_KEY", "").strip():
        monkeypatch.setenv("OPENROUTER_API_KEY", "unused-food-recognition-integration-test")

    provider = importlib.import_module(
        "backend.app.modules.nutrition.providers.fatsecret_client"
    )

    if (
        provider.CLIENT_ID != os.environ["FATSECRET_CLIENT_ID"]
        or provider.CLIENT_SECRET != os.environ["FATSECRET_CLIENT_SECRET"]
    ):
        pytest.fail(
            "FatSecret client was imported before live credentials were loaded. "
            "Run this test in a fresh Python process."
        )

    # Start with a clean cache and observe real OAuth POSTs without mocking them.
    with provider._token_lock:
        provider._access_token = None
        provider._token_expiry = 0.0

    original_post = provider.requests.post
    oauth_request_count = 0

    def count_real_oauth_requests(*args, **kwargs):
        nonlocal oauth_request_count
        oauth_request_count += 1
        return original_post(*args, **kwargs)

    monkeypatch.setattr(provider.requests, "post", count_real_oauth_requests)

    first_token = provider.get_access_token()
    second_token = provider.get_access_token()
    if not first_token or first_token != second_token:
        pytest.fail("FatSecret OAuth token was not returned consistently.")
    if oauth_request_count != 1:
        pytest.fail("Repeated token access did not reuse the cached OAuth token.")

    query = os.getenv("FATSECRET_LIVE_QUERY", "banana").strip()
    if not query:
        pytest.fail("FATSECRET_LIVE_QUERY must not be empty.")

    from backend.app.main import create_app
    from backend.app.modules.food_analysis import service as food_analysis_service

    def recognize_foods_without_external_model(_image):
        return [{"search_query": query, "density_g_cm3": 1.0}]

    def provide_deterministic_geometry(
        _image_bytes,
        _detected_foods,
        _media_type,
        *,
        validate_mask_payloads=True,
    ):
        return {
            "foods": [
                {
                    "label": query,
                    "volume_cm3": 100.0,
                    "volume_status": "valid",
                    "mask_b64": base64.b64encode(b"integration-mask").decode("ascii"),
                }
            ]
        }

    monkeypatch.setattr(
        food_analysis_service,
        "recognize_foods",
        recognize_foods_without_external_model,
    )
    monkeypatch.setattr(
        food_analysis_service,
        "detect_geometry",
        provide_deterministic_geometry,
    )

    image_buffer = BytesIO()
    Image.new("RGB", (16, 16), color="white").save(image_buffer, format="JPEG")
    image_bytes = image_buffer.getvalue()

    app = create_app(cors_origins=[])
    with TestClient(app) as backend:
        response = backend.post(
            "/upload-image",
            files={
                "file": (
                    "fatsecret-integration.jpg",
                    image_bytes,
                    "image/jpeg",
                )
            },
        )

    if response.status_code != 200:
        pytest.fail(
            f"ActualPlate /upload-image returned HTTP {response.status_code}."
        )

    payload = response.json()
    foods = payload.get("foods") if isinstance(payload, dict) else None
    if not isinstance(foods, list) or len(foods) != 1:
        pytest.fail(
            "ActualPlate did not return one nutrition result from the live "
            "FatSecret lookup. Check the selected food query and provider account."
        )

    result = foods[0]
    if not isinstance(result, dict) or result.get("error"):
        pytest.fail("ActualPlate returned an unsuccessful nutrition result.")

    if not isinstance(result.get("food_name"), str) or not result["food_name"].strip():
        pytest.fail("FatSecret result did not contain a valid food name.")
    if not isinstance(result.get("food_id"), str) or not result["food_id"].strip():
        pytest.fail("FatSecret result did not contain a valid food identifier.")
    if result.get("mass_g") != 100.0:
        pytest.fail("ActualPlate did not preserve the expected 100 g test mass.")

    reference_serving = result.get("reference_serving")
    if not isinstance(reference_serving, dict):
        pytest.fail("ActualPlate response is missing the normalized reference serving.")

    reference_grams = reference_serving.get("grams")
    if (
        reference_serving.get("unit") != "g"
        or isinstance(reference_grams, bool)
        or not isinstance(reference_grams, (int, float))
        or not math.isfinite(reference_grams)
        or reference_grams <= 0
    ):
        pytest.fail(
            "FatSecret reference serving was not normalized to a positive finite gram weight."
        )

    nutrition = result.get("nutrition")
    required_nutrients = (
        "calories",
        "protein",
        "fat",
        "carbohydrate",
        "fiber",
        "sugar",
        "sodium",
    )
    if not isinstance(nutrition, dict):
        pytest.fail("ActualPlate response is missing the nutrition object.")

    for nutrient in required_nutrients:
        value = nutrition.get(nutrient)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            pytest.fail(
                f"ActualPlate returned an invalid {nutrient} value from FatSecret."
            )

    if oauth_request_count != 1:
        pytest.fail(
            "The backend request unexpectedly fetched another OAuth token "
            "instead of reusing the cached token."
        )
