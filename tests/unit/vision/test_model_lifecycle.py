from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
import sys
import time

import pytest
import torch

from vision_service.modules.food_analysis.inference import models


@pytest.fixture(autouse=True)
def reset_model_state():
    """Isolate the process-scoped singleton between lifecycle tests."""
    with models._state_lock:
        previous_bundle = models._model_bundle
        previous_state = models._initialization_state
        previous_device = models._selected_device
        models._model_bundle = None
        models._initialization_state = models.ModelInitializationState.NOT_INITIALIZED
        models._selected_device = None

    yield

    with models._state_lock:
        models._model_bundle = previous_bundle
        models._initialization_state = previous_state
        models._selected_device = previous_device


def install_fake_loaders(monkeypatch, *, delay_seconds=0):
    calls = {"grounding_dino": 0, "sam2": 0, "moge": 0}
    components = {
        "grounding_dino": (object(), object()),
        "sam2": object(),
        "moge": object(),
    }

    def loader(name):
        def load(device):
            calls[name] += 1
            if delay_seconds:
                time.sleep(delay_seconds)
            return components[name]
        return load

    monkeypatch.setattr(models, "_load_grounding_dino", loader("grounding_dino"))
    monkeypatch.setattr(models, "_load_sam2_predictor", loader("sam2"))
    monkeypatch.setattr(models, "_load_moge", loader("moge"))
    monkeypatch.setattr(models, "VISION_DEVICE", "cpu")
    return calls, components


def test_first_initialization_loads_all_models_and_selects_cpu(monkeypatch):
    calls, components = install_fake_loaders(monkeypatch)

    bundle = models.ensure_models_loaded()

    assert bundle.device == torch.device("cpu")
    assert bundle.processor is components["grounding_dino"][0]
    assert bundle.grounding_dino is components["grounding_dino"][1]
    assert bundle.sam2_predictor is components["sam2"]
    assert bundle.moge_model is components["moge"]
    assert calls == {"grounding_dino": 1, "sam2": 1, "moge": 1}
    assert models.get_model_status() == {
        "state": "ready",
        "models_loaded": True,
        "device": "cpu",
    }


def test_repeated_initialization_reuses_the_same_process_bundle(monkeypatch):
    calls, _ = install_fake_loaders(monkeypatch)

    first = models.ensure_models_loaded()
    second = models.ensure_models_loaded()

    assert first is second
    assert calls == {"grounding_dino": 1, "sam2": 1, "moge": 1}


def test_concurrent_initialization_loads_each_model_only_once(monkeypatch):
    calls, _ = install_fake_loaders(monkeypatch, delay_seconds=0.02)

    with ThreadPoolExecutor(max_workers=8) as executor:
        bundles = list(executor.map(lambda _: models.ensure_models_loaded(), range(16)))

    assert len({id(bundle) for bundle in bundles}) == 1
    assert calls == {"grounding_dino": 1, "sam2": 1, "moge": 1}


def test_partial_initialization_failure_does_not_publish_models(monkeypatch):
    calls = {"grounding_dino": 0, "sam2": 0, "moge": 0}
    monkeypatch.setattr(models, "VISION_DEVICE", "cpu")

    def load_grounding(device):
        calls["grounding_dino"] += 1
        return object(), object()

    def fail_sam2(device):
        calls["sam2"] += 1
        raise RuntimeError("simulated SAM2 loading failure")

    def load_moge(device):
        calls["moge"] += 1
        return object()

    monkeypatch.setattr(models, "_load_grounding_dino", load_grounding)
    monkeypatch.setattr(models, "_load_sam2_predictor", fail_sam2)
    monkeypatch.setattr(models, "_load_moge", load_moge)

    with pytest.raises(models.ModelInitializationError):
        models.ensure_models_loaded()

    assert models._model_bundle is None
    assert models.models_loaded() is False
    assert models.get_model_status()["state"] == "failed"
    assert calls == {"grounding_dino": 1, "sam2": 1, "moge": 0}


def test_initialization_can_retry_after_a_failure(monkeypatch):
    calls = {"grounding_dino": 0, "sam2": 0, "moge": 0}
    monkeypatch.setattr(models, "VISION_DEVICE", "cpu")

    def load_grounding(device):
        calls["grounding_dino"] += 1
        return object(), object()

    def load_sam2(device):
        calls["sam2"] += 1
        if calls["sam2"] == 1:
            raise RuntimeError("temporary checkpoint download failure")
        return object()

    def load_moge(device):
        calls["moge"] += 1
        return object()

    monkeypatch.setattr(models, "_load_grounding_dino", load_grounding)
    monkeypatch.setattr(models, "_load_sam2_predictor", load_sam2)
    monkeypatch.setattr(models, "_load_moge", load_moge)

    with pytest.raises(models.ModelInitializationError):
        models.ensure_models_loaded()

    bundle = models.ensure_models_loaded()

    assert bundle.device == torch.device("cpu")
    assert models.models_loaded() is True
    assert models.get_model_status()["state"] == "ready"
    assert calls == {"grounding_dino": 2, "sam2": 2, "moge": 1}


def test_explicit_cuda_request_fails_when_cuda_is_unavailable(monkeypatch):
    calls, _ = install_fake_loaders(monkeypatch)
    monkeypatch.setattr(models, "VISION_DEVICE", "cuda")
    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: False)

    with pytest.raises(models.ModelInitializationError) as error:
        models.ensure_models_loaded()

    assert isinstance(error.value.__cause__, models.DeviceConfigurationError)
    assert "CUDA is unavailable" in str(error.value.__cause__)
    assert calls == {"grounding_dino": 0, "sam2": 0, "moge": 0}
    assert models.get_model_status()["state"] == "failed"


def test_unknown_device_configuration_fails_explicitly(monkeypatch):
    calls, _ = install_fake_loaders(monkeypatch)
    monkeypatch.setattr(models, "VISION_DEVICE", "tpu")

    with pytest.raises(models.ModelInitializationError) as error:
        models.ensure_models_loaded()

    assert isinstance(error.value.__cause__, models.DeviceConfigurationError)
    assert "VISION_DEVICE must be" in str(error.value.__cause__)
    assert calls == {"grounding_dino": 0, "sam2": 0, "moge": 0}


def test_cuda_index_out_of_range_fails_explicitly(monkeypatch):
    calls, _ = install_fake_loaders(monkeypatch)
    monkeypatch.setattr(models, "VISION_DEVICE", "cuda:2")
    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(models.torch.cuda, "device_count", lambda: 1)

    with pytest.raises(models.ModelInitializationError) as error:
        models.ensure_models_loaded()

    assert isinstance(error.value.__cause__, models.DeviceConfigurationError)
    assert "only 1 CUDA device(s) are available" in str(error.value.__cause__)
    assert calls == {"grounding_dino": 0, "sam2": 0, "moge": 0}


def test_model_loaders_place_each_model_on_the_selected_device(monkeypatch):
    moved_devices = []
    evaluated_models = []

    class FakeModel:
        def to(self, device):
            moved_devices.append(device)
            return self

        def eval(self):
            evaluated_models.append(self)
            return self

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model_id):
            return object()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id):
            return FakeModel()

    transformers = ModuleType("transformers")
    transformers.AutoProcessor = FakeAutoProcessor
    transformers.AutoModelForZeroShotObjectDetection = FakeAutoModel
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    class FakeSamPredictor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            assert kwargs["device"] == "cpu"
            return SimpleNamespace(model=FakeModel())

    sam2_package = ModuleType("sam2")
    sam2_package.__path__ = []
    sam2_predictor_module = ModuleType("sam2.sam2_image_predictor")
    sam2_predictor_module.SAM2ImagePredictor = FakeSamPredictor
    monkeypatch.setitem(sys.modules, "sam2", sam2_package)
    monkeypatch.setitem(
        sys.modules,
        "sam2.sam2_image_predictor",
        sam2_predictor_module,
    )

    class FakeMoGeModel:
        @staticmethod
        def from_pretrained(model_id):
            return FakeModel()

    moge_package = ModuleType("moge")
    moge_package.__path__ = []
    moge_model_package = ModuleType("moge.model")
    moge_model_package.__path__ = []
    moge_v2_module = ModuleType("moge.model.v2")
    moge_v2_module.MoGeModel = FakeMoGeModel
    monkeypatch.setitem(sys.modules, "moge", moge_package)
    monkeypatch.setitem(sys.modules, "moge.model", moge_model_package)
    monkeypatch.setitem(sys.modules, "moge.model.v2", moge_v2_module)

    device = torch.device("cpu")
    models._load_grounding_dino(device)
    models._load_sam2_predictor(device)
    models._load_moge(device)

    assert moved_devices == [device, device, device]
    assert len(evaluated_models) == 3



def test_none_model_component_is_not_reported_as_ready(monkeypatch):
    calls, _ = install_fake_loaders(monkeypatch)
    monkeypatch.setattr(models, "_load_sam2_predictor", lambda device: None)

    with pytest.raises(models.ModelInitializationError) as error:
        models.ensure_models_loaded()

    assert isinstance(error.value.__cause__, RuntimeError)
    assert "sam2_predictor" in str(error.value.__cause__)
    assert models._model_bundle is None
    assert models.get_model_status()["state"] == "failed"
    assert calls == {"grounding_dino": 1, "sam2": 0, "moge": 0}


def test_auto_device_prefers_available_cuda(monkeypatch):
    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(models.torch.cuda, "device_count", lambda: 2)

    assert models._resolve_device("auto") == torch.device("cuda:0")


def test_auto_device_falls_back_to_cpu_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: False)

    assert models._resolve_device("auto") == torch.device("cpu")


def test_explicit_cuda_device_is_passed_to_every_model_loader(monkeypatch):
    selected_devices = []
    monkeypatch.setattr(models, "VISION_DEVICE", "cuda:1")
    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(models.torch.cuda, "device_count", lambda: 2)

    def load_grounding(device):
        selected_devices.append(("grounding_dino", device))
        return object(), object()

    def load_sam2(device):
        selected_devices.append(("sam2", device))
        return object()

    def load_moge(device):
        selected_devices.append(("moge", device))
        return object()

    monkeypatch.setattr(models, "_load_grounding_dino", load_grounding)
    monkeypatch.setattr(models, "_load_sam2_predictor", load_sam2)
    monkeypatch.setattr(models, "_load_moge", load_moge)

    bundle = models.ensure_models_loaded()

    assert bundle.device == torch.device("cuda:1")
    assert selected_devices == [
        ("grounding_dino", torch.device("cuda:1")),
        ("sam2", torch.device("cuda:1")),
        ("moge", torch.device("cuda:1")),
    ]
