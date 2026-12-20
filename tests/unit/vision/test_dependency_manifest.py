from pathlib import Path

import pytest

from vision_service.install_dependencies import (
    read_runtime_dependency_contract,
    resolve_torch_index_url,
)
from vision_service.dependency_smoke_test import _require_version


def test_runtime_manifest_pins_a_matching_torch_and_torchvision_pair():
    contract = read_runtime_dependency_contract()

    assert contract.torch_version == "2.14.1"
    assert contract.torchvision_version == "0.29.1"


def test_sam2_is_pinned_to_the_official_meta_repository():
    contract = read_runtime_dependency_contract()

    assert "github.com/facebookresearch/sam2.git@" in contract.sam2_requirement
    assert contract.sam2_commit == "2b90b9f5ceec907a1c18123530e92e794ad901a4"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "https://download.pytorch.org/whl/cu126"),
        ("https://download.pytorch.org/whl/cpu", "https://download.pytorch.org/whl/cpu"),
        ("https://download.pytorch.org/whl/cu130", "https://download.pytorch.org/whl/cu130"),
        ("https://download.pytorch.org/whl/cu132", "https://download.pytorch.org/whl/cu132"),
    ],
)
def test_torch_index_url_allows_supported_official_builds(monkeypatch, value, expected):
    monkeypatch.delenv("VISION_TORCH_INDEX_URL", raising=False)
    assert resolve_torch_index_url(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "https://pypi.org/simple",
        "https://download.pytorch.org/whl/cu128",
        "https://download.pytorch.org/whl/nightly/cu132",
    ],
)
def test_torch_index_url_rejects_unsupported_build_sources(value):
    with pytest.raises(ValueError):
        resolve_torch_index_url(value)


def test_manifest_remains_separate_from_backend_root_requirements():
    root = Path(__file__).resolve().parents[3]
    backend_manifest = (root / "requirements.txt").read_text(encoding="utf-8").lower()
    vision_manifest = (root / "vision_service" / "requirements.txt").read_text(encoding="utf-8").lower()

    assert "torch==" not in backend_manifest
    assert "torchvision==" not in backend_manifest
    assert "transformers==" not in backend_manifest
    assert "sam-2 @ git+" in vision_manifest



def test_huggingface_hub_is_pinned_for_transformers_and_moge_compatibility():
    root = Path(__file__).resolve().parents[3]
    manifest = (root / "vision_service" / "requirements.txt").read_text(encoding="utf-8")

    assert "transformers==5.27.1" in manifest
    assert "huggingface-hub==2.8.0" in manifest
    assert "psutil==7.2.2" in manifest
    assert "utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" in manifest



def test_cuda_runtime_wheel_mapping_is_explicit():
    from vision_service.dependency_smoke_test import EXPECTED_VERSIONS

    assert EXPECTED_VERSIONS["torch"] == "2.14.1"
    assert EXPECTED_VERSIONS["torchvision"] == "0.29.1"
    assert EXPECTED_VERSIONS["transformers"] == "5.27.1"



def test_runtime_smoke_requires_exact_local_version_for_moge(monkeypatch):
    monkeypatch.setattr(
        "vision_service.dependency_smoke_test.importlib.metadata.version",
        lambda _name: "2.0.0+actualplate.7ff472d",
    )

    assert _require_version(
        "actualplate-moge-v2-runtime",
        "2.0.0+actualplate.7ff472d",
    ) == "2.0.0+actualplate.7ff472d"


def test_runtime_smoke_accepts_platform_torch_build_suffix(monkeypatch):
    monkeypatch.setattr(
        "vision_service.dependency_smoke_test.importlib.metadata.version",
        lambda _name: "2.14.1+cpu",
    )

    assert _require_version("torch", "2.14.1") == "2.14.1+cpu"
