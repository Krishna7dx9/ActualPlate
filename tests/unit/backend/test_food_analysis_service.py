import asyncio
from unittest.mock import call, patch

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
    )


def test_merge_volumes_aggregates_duplicate_food_labels():
    foods_data = [
        {"label": "pizza", "volume_cm3": 100.0},
        {"label": "pizza", "volume_cm3": 50.0},
        {"label": "fries", "volume_cm3": 30.0},
        {"label": "", "volume_cm3": 20.0},
        {"label": "sauce", "volume_cm3": 0.0},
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
        {"label": "pizza", "volume_cm3": 100.0},
        {"label": "pizza", "volume_cm3": 50.0},
        {"label": "fries", "volume_cm3": 30.0},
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
            "format_nutrition_response",
            side_effect=lambda data, mass: {
                "food": data["food"],
                "mass_g": mass,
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
        call({"food": "pizza"}, 135.0),
        call({"food": "fries"}, 15.0),
    ]


def test_build_nutrition_results_skips_provider_errors():
    detected_foods = [
        {"search_query": "pizza", "density_g_cm3": 0.9},
    ]

    foods_data = [
        {"label": "pizza", "volume_cm3": 100.0},
    ]

    with (
        patch.object(
            service,
            "search_food",
            return_value={"error": "Provider unavailable"},
        ),
        patch.object(service, "format_nutrition_response") as mock_formatter,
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
    foods_data = [{"label": "pizza", "volume_cm3": 100.0}]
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
        {"label": "pizza", "volume_cm3": 100.0},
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
