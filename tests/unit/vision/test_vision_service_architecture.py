from pathlib import Path


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def test_vision_service_uses_backend_aligned_application_boundaries():
    root = _repository_root()
    food_analysis = root / "vision_service" / "modules" / "food_analysis"

    assert (food_analysis / "router.py").is_file()
    assert (food_analysis / "service.py").is_file()
    assert (food_analysis / "providers").is_dir()
    assert (food_analysis / "inference" / "stages").is_dir()
    assert (food_analysis / "contracts.py").is_file()
    assert (root / "vision_service" / "modules" / "health" / "router.py").is_file()
    assert (root / "vision_service" / "observability").is_dir()


def test_inference_types_and_api_response_types_are_separated():
    root = _repository_root()
    inference_types = (
        root / "vision_service/modules/food_analysis/inference/types.py"
    ).read_text(encoding="utf-8")
    response_types = (
        root / "vision_service/modules/food_analysis/types.py"
    ).read_text(encoding="utf-8")

    assert "class InferenceResult" in inference_types
    assert "class FoodDetection" in inference_types
    assert "class DetectResponse" in response_types
    assert "class ErrorResponse" in response_types
    assert "class InferenceResult" not in response_types


def test_model_lifecycle_delegates_model_construction_to_providers():
    root = _repository_root()
    lifecycle = (
        root / "vision_service/modules/food_analysis/inference/models.py"
    ).read_text(encoding="utf-8")

    assert "providers.grounding_dino" in lifecycle
    assert "providers.sam2" in lifecycle
    assert "providers.moge" in lifecycle
    assert "from transformers" not in lifecycle
    assert "from sam2" not in lifecycle
    assert "from moge" not in lifecycle


def test_application_service_orchestrates_inference_without_serialization_logic():
    root = _repository_root()
    service = (
        root / "vision_service/modules/food_analysis/service.py"
    ).read_text(encoding="utf-8")
    response_builder = (
        root / "vision_service/modules/food_analysis/response_builder.py"
    ).read_text(encoding="utf-8")

    assert "detect_and_measure" in service
    assert "build_detection_response" in service
    assert '"mask_b64"' not in service
    assert "encode_mask_png" in response_builder
    assert "validate_detect_response" in response_builder


def test_runtime_tools_and_all_tests_stay_outside_application_packages():
    root = _repository_root()

    assert (root / "scripts/vision_service/bootstrap.sh").is_file()
    assert (root / "scripts/vision_service/launch_colab.py").is_file()
    assert (root / "scripts/vision_service/install_dependencies.py").is_file()
    assert (root / "scripts/vision_service/verify_model_inference.py").is_file()

    assert (root / "tests/integration/backend/test_fatsecret_live.py").is_file()
    assert (root / "tests/integration/vision/test_dependency_smoke.py").is_file()
    assert not (root / "integration_tests").exists()

    assert not (root / "vision_service/server.py").exists()
    assert not (root / "vision_service/bootstrap.sh").exists()
    assert not (root / "vision_service/verify_model_inference.py").exists()
