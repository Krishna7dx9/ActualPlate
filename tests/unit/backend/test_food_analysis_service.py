import asyncio
from unittest.mock import call, patch

import pytest

from backend.app.modules.food_analysis import service
from backend.app.modules.food_analysis.types import ValidatedImage


def test_recognize_foods_passes_original_media_type_to_provider():
    image = ValidatedImage(
        content=b"original-png-bytes",
        media_type="image/png",
        extension=".png",
    )

    with patch.object(service, "detect_food", return_value=[]) as mock_detect_food:
        result = service.recognize_foods(image)

    assert result == []
    mock_detect_food.assert_called_once_with(
        image.content,
        media_type="image/png",
    )


def test_build_scale_map_preserves_individual_food_estimates():
    detected_foods = [
        {
            "search_query": " Pizza ",
            "estimated_thickness_cm": 2.0,
            "estimated_diameter_cm": 20.0,
        },
        {
            "search_query": "FRIES",
            "estimated_thickness_cm": 0.5,
            "estimated_diameter_cm": 8.0,
        },
    ]

    result = service.build_scale_map(detected_foods)

    assert result == {
        "pizza": {"thickness": 2.0, "diameter": 20.0},
        "fries": {"thickness": 0.5, "diameter": 8.0},
    }


def test_detect_geometry_sends_scale_map_and_labels():
    detected_foods = [
        {"search_query": "pizza", "estimated_thickness_cm": 2.0,
         "estimated_diameter_cm": 20.0},
        {"search_query": "fries", "estimated_thickness_cm": 0.5,
         "estimated_diameter_cm": 8.0},
    ]

    expected_response = {"foods": []}

    with patch.object(
        service.vision_service_client,
        "detect",
        return_value=expected_response,
    ) as mock_detect:
        image_bytes = b"original-png-bytes"
        result = service.detect_geometry(image_bytes, detected_foods, "image/png")

    assert result == expected_response

    mock_detect.assert_called_once_with(
        image_bytes=b"original-png-bytes",
        labels=["pizza", "fries"],
        media_type="image/png",
        scale_map={
            "pizza": {"thickness": 2.0, "diameter": 20.0},
            "fries": {"thickness": 0.5, "diameter": 8.0},
        },
        validate_mask_payloads=True,
    )


def test_merge_volumes_aggregates_duplicate_food_labels():
    foods_data = [
        {"label": "pizza", "volume_cm3": 100.0, "volume_status": "valid"},
        {"label": "pizza", "volume_cm3": 50.0, "volume_status": "valid"},
        {"label": "fries", "volume_cm3": 30.0, "volume_status": "valid"},
        {"label": "", "volume_cm3": 20.0, "volume_status": "valid"},
        {"label": "sauce", "volume_cm3": 0.0, "volume_status": "unreliable"},
    ]

    result = service.merge_volumes(foods_data)

    assert result == {
        "pizza": 150.0,
        "fries": 30.0,
    }


def test_build_nutrition_results_uses_each_food_density():
    detected_foods = [
        {"search_query": "pizza", "density_g_cm3": 0.9},
        {"search_query": "fries", "density_g_cm3": 0.5},
        {"search_query": "sauce", "density_g_cm3": 1.0},
    ]

    foods_data = [
        {"label": "pizza", "volume_cm3": 100.0, "volume_status": "valid"},
        {"label": "pizza", "volume_cm3": 50.0, "volume_status": "valid"},
        {"label": "fries", "volume_cm3": 30.0, "volume_status": "valid"},
    ]

    with (
        patch.object(
            service,
            "search_food",
            side_effect=[
                {"food": "pizza"},
                {"food": "fries"},
            ],
        ) as mock_search,
        patch.object(
            service,
            "scale_nutrition_to_mass",
            side_effect=lambda data, mass_g: {
                "food": data["food"],
                "mass_g": mass_g,
            },
        ) as mock_formatter,
    ):
        result = service.build_nutrition_results(
            detected_foods,
            foods_data,
        )

    assert result == [
        {"food": "pizza", "mass_g": 135.0},
        {"food": "fries", "mass_g": 15.0},
    ]

    assert mock_search.call_args_list == [
        call("pizza"),
        call("fries"),
    ]

    assert mock_formatter.call_args_list == [
        call({"food": "pizza"}, mass_g=135.0),
        call({"food": "fries"}, mass_g=15.0),
    ]


def test_build_nutrition_results_skips_provider_errors():
    detected_foods = [
        {"search_query": "pizza", "density_g_cm3": 0.9},
    ]

    foods_data = [
        {"label": "pizza", "volume_cm3": 100.0, "volume_status": "valid"},
    ]

    with (
        patch.object(
            service,
            "search_food",
            return_value={"error": "Provider unavailable"},
        ),
        patch.object(service, "scale_nutrition_to_mass") as mock_formatter,
    ):
        result = service.build_nutrition_results(
            detected_foods,
            foods_data,
        )

    assert result == []
    mock_formatter.assert_not_called()


def test_build_response_removes_masks_without_mutating_source():
    detected_foods = [{"search_query": "pizza"}]

    foods_data = [
        {
            "label": "pizza",
            "volume_cm3": 100.0,
            "mask_b64": "large-mask",
        }
    ]

    with patch.object(
        service,
        "aggregate_nutrition",
        return_value={"calories": 300},
    ):
        result = service.build_response(
            detected_foods,
            foods_data,
            [{"calories": 300}],
            strip_masks=True,
        )

    assert result["foods"] == [{"calories": 300}]
    assert result["total_detected"] == 1
    assert result["total_nutrition"] == {"calories": 300}
    assert "mask_b64" not in result["geometry"][0]

    # Original geometry must remain unchanged.
    assert foods_data[0]["mask_b64"] == "large-mask"


def test_process_image_returns_error_when_no_food_is_detected():
    with (
        patch.object(service, "recognize_foods", return_value=[]),
        patch.object(service, "detect_geometry") as mock_geometry,
    ):
        result = asyncio.run(service.process_image(ValidatedImage(b"fake-image-data", "image/png", ".png")))

    assert result == {"error": "Food not detected"}
    mock_geometry.assert_not_called()


def test_process_image_uses_image_bytes_and_offloads_blocking_operations():
    import threading

    image = ValidatedImage(
        content=b"original-png-bytes",
        media_type="image/png",
        extension=".png",
    )
    detected_foods = [{"search_query": "pizza"}]
    foods_data = [{"label": "pizza", "volume_cm3": 100.0, "mask_b64": "bWFzaw=="}]
    event_loop_thread = threading.get_ident()
    worker_threads = []

    def fake_recognize_foods(validated_image):
        worker_threads.append(threading.get_ident())
        assert validated_image is image
        return detected_foods

    def fake_detect_geometry(image_bytes, foods, media_type):
        worker_threads.append(threading.get_ident())
        assert image_bytes == image.content
        assert foods == detected_foods
        assert media_type == image.media_type
        return {"foods": foods_data}

    def fake_nutrition_results(foods, geometry):
        worker_threads.append(threading.get_ident())
        return [{"calories": 300}]

    with (
        patch.object(
            service,
            "recognize_foods",
            side_effect=fake_recognize_foods,
        ),
        patch.object(
            service,
            "detect_geometry",
            side_effect=fake_detect_geometry,
        ),
        patch.object(
            service,
            "build_nutrition_results",
            side_effect=fake_nutrition_results,
        ),
        patch.object(
            service,
            "aggregate_nutrition",
            return_value={"calories": 300},
        ),
    ):
        result = asyncio.run(service.process_image(image))

    assert result["geometry"] == foods_data
    assert result["vlm_output"] == detected_foods
    assert result["foods"] == [{"calories": 300}]
    assert result["total_detected"] == 1
    assert worker_threads
    assert all(thread_id != event_loop_thread for thread_id in worker_threads)


def test_build_nutrition_results_logs_provider_exceptions():
    detected_foods = [
        {"search_query": "pizza", "density_g_cm3": 0.9},
    ]
    foods_data = [
        {"label": "pizza", "volume_cm3": 100.0, "volume_status": "valid"},
    ]

    with (
        patch.object(
            service,
            "search_food",
            side_effect=RuntimeError("provider connection failed"),
        ),
        patch.object(service.logger, "exception") as mock_log_exception,
    ):
        result = service.build_nutrition_results(
            detected_foods,
            foods_data,
        )

    assert result == []
    mock_log_exception.assert_called_once_with(
        "Nutrition enrichment failed for a detected food",
        extra={"event": "nutrition_enrichment_failed"},
    )


def test_build_scale_map_preserves_missing_and_invalid_estimates_as_unavailable():
    detected_foods = [
        {
            "search_query": "bagel",
            "estimated_diameter_cm": 10.0,
            "estimated_thickness_cm": None,
        },
        {
            "search_query": "fries",
            "estimated_diameter_cm": float("inf"),
            "estimated_thickness_cm": True,
        },
    ]

    assert service.build_scale_map(detected_foods) == {
        "bagel": {"thickness": None, "diameter": 10.0},
        "fries": {"thickness": None, "diameter": None},
    }


def test_merge_volumes_ignores_non_positive_non_finite_and_boolean_values():
    foods_data = [
        {"label": "pizza", "volume_cm3": 100.0, "volume_status": "valid"},
        {"label": "pizza", "volume_cm3": float("nan"), "volume_status": "valid"},
        {"label": "fries", "volume_cm3": float("inf"), "volume_status": "valid"},
        {"label": "sauce", "volume_cm3": 0.0, "volume_status": "unreliable"},
        {"label": "rice", "volume_cm3": -2.0, "volume_status": "valid"},
        {"label": "burger", "volume_cm3": True, "volume_status": "valid"},
        {"label": "", "volume_cm3": 10.0, "volume_status": "valid"},
        {"label": "unsafe", "volume_cm3": 250.0, "volume_status": "unreliable"},
    ]

    assert service.merge_volumes(foods_data) == {"pizza": 100.0}


def test_build_nutrition_results_never_scales_unreliable_volume():
    detected_foods = [
        {"search_query": "pizza", "density_g_cm3": 0.9},
    ]
    foods_data = [
        {"label": "pizza", "volume_cm3": 500.0, "volume_status": "unreliable"},
    ]

    with (
        patch.object(service, "search_food") as mock_search,
        patch.object(service, "scale_nutrition_to_mass") as mock_scaler,
    ):
        result = service.build_nutrition_results(detected_foods, foods_data)

    assert result == []
    mock_search.assert_not_called()
    mock_scaler.assert_not_called()


def test_merge_volumes_never_uses_unreliable_volume_for_nutrition():
    foods_data = [
        {"label": "pizza", "volume_cm3": 100.0, "volume_status": "valid"},
        {"label": "pizza", "volume_cm3": 500.0, "volume_status": "unreliable"},
    ]

    assert service.merge_volumes(foods_data) == {"pizza": 100.0}


def test_merge_volumes_rejects_overflowed_totals():
    foods_data = [
        {"label": "pizza", "volume_cm3": 1e308, "volume_status": "valid"},
        {"label": "pizza", "volume_cm3": 1e308, "volume_status": "valid"},
    ]

    assert service.merge_volumes(foods_data) == {}


def test_build_nutrition_results_skips_invalid_density_and_mass():
    detected_foods = [
        {"search_query": "bad-density", "density_g_cm3": float("nan")},
        {"search_query": "boolean-density", "density_g_cm3": True},
        {"search_query": "pizza", "density_g_cm3": 0.9},
        {"search_query": "overflow", "density_g_cm3": 1e308},
    ]
    foods_data = [
        {"label": "bad-density", "volume_cm3": 100.0, "volume_status": "valid"},
        {"label": "boolean-density", "volume_cm3": 100.0, "volume_status": "valid"},
        {"label": "pizza", "volume_cm3": 100.0, "volume_status": "valid"},
        {"label": "overflow", "volume_cm3": 1e308, "volume_status": "valid"},
    ]

    with (
        patch.object(service, "search_food", return_value={"food": "pizza"}) as mock_search,
        patch.object(
            service,
            "scale_nutrition_to_mass",
            return_value={"food": "pizza", "mass_g": 90.0},
        ) as mock_formatter,
    ):
        result = service.build_nutrition_results(detected_foods, foods_data)

    assert result == [{"food": "pizza", "mass_g": 90.0}]
    mock_search.assert_called_once_with("pizza")
    mock_formatter.assert_called_once_with({"food": "pizza"}, mass_g=90.0)


def test_build_response_preserves_masks_and_reports_exact_detection_count():
    foods_data = [
        {"label": "pizza", "volume_cm3": 100.0, "mask_b64": "cGl6emEtbWFzaw=="},
        {"label": "fries", "volume_cm3": None, "mask_b64": "ZnJpZXMtbWFzaw=="},
    ]

    with patch.object(service, "aggregate_nutrition", return_value={}):
        result = service.build_response([], foods_data, [])

    assert result["total_detected"] == 2
    assert len(result["geometry"]) == 2
    assert result["geometry"][0]["mask_b64"] == foods_data[0]["mask_b64"]
    assert result["geometry"][1]["mask_b64"] == foods_data[1]["mask_b64"]


def test_build_response_rejects_missing_mask_in_normal_response():
    foods_data = [{"label": "pizza", "volume_cm3": 100.0}]

    with pytest.raises(ValueError, match="missing a food mask"):
        service.build_response([], foods_data, [])



def test_image_analysis_rejects_scaling_errors_before_aggregation():
    from backend.app.modules.nutrition.nutrition_scaler import NutritionScalingError

    detected_foods = [{"search_query": "rice", "density_g_cm3": 0.8}]
    foods_data = [{"label": "rice", "volume_cm3": 100.0, "volume_status": "valid"}]

    with (
        patch.object(service, "search_food", return_value={"food_name": "Rice"}),
        patch.object(
            service,
            "scale_nutrition_to_mass",
            side_effect=NutritionScalingError("invalid nutrient"),
        ) as mock_scaler,
    ):
        results = service.build_nutrition_results(detected_foods, foods_data)

    assert results == []
    mock_scaler.assert_called_once_with({"food_name": "Rice"}, mass_g=80.0)


def test_image_analysis_keeps_other_foods_when_one_scaling_record_is_invalid():
    from backend.app.modules.nutrition.nutrition_scaler import NutritionScalingError

    detected_foods = [
        {"search_query": "rice", "density_g_cm3": 0.8},
        {"search_query": "beans", "density_g_cm3": 0.9},
    ]
    foods_data = [
        {"label": "rice", "volume_cm3": 100.0, "volume_status": "valid"},
        {"label": "beans", "volume_cm3": 50.0, "volume_status": "valid"},
    ]

    with (
        patch.object(service, "search_food", side_effect=[
            {"food_name": "Rice"},
            {"food_name": "Beans"},
        ]),
        patch.object(service, "scale_nutrition_to_mass", side_effect=[
            NutritionScalingError("invalid rice"),
            {"food_name": "Beans", "mass_g": 45.0, "nutrition": {"calories": 80}},
        ]),
        patch.object(service.logger, "warning") as mock_warning,
    ):
        results = service.build_nutrition_results(detected_foods, foods_data)

    assert results == [
        {"food_name": "Beans", "mass_g": 45.0, "nutrition": {"calories": 80}}
    ]
    assert mock_warning.call_args.kwargs["extra"]["event"] == "nutrition_scaling_failed"
