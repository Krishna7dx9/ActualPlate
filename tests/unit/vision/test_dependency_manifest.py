from pathlib import Path

import pytest

from scripts.vision_service.install_dependencies import (
    read_runtime_dependency_contract,
    resolve_torch_index_url,
)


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


def test_runtime_manifest_contains_only_direct_application_dependencies():
    root = Path(__file__).resolve().parents[3]
    manifest = (root / "vision_service" / "requirements.txt").read_text(encoding="utf-8")

    assert "transformers==5.27.1" in manifest
    assert "huggingface-hub==2.8.0" in manifest
    assert "psutil==" not in manifest
    assert "requests==" not in manifest
    assert "nest-asyncio==" not in manifest
    assert "utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" in manifest


def test_cuda_runtime_wheel_mapping_is_explicit():
    root = Path(__file__).resolve().parents[3]
    manifest = (root / "vision_service" / "requirements.txt").read_text(encoding="utf-8")

    assert "torch==2.14.1" in manifest
    assert "torchvision==0.29.1" in manifest
    assert "transformers==5.27.1" in manifest
