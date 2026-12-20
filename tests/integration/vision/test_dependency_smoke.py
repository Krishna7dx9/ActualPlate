"""Verify pinned Vision Service dependencies, model imports and native operations."""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import os
import sys
import unittest


EXPECTED_VERSIONS = {
    "numpy": "2.4.6",
    "torch": "2.14.1",
    "torchvision": "0.29.1",
    "transformers": "5.27.1",
    "opencv-python-headless": "5.1.0.95",
    "pillow": "13.0.0",
    "scipy": "1.17.1",
    "huggingface-hub": "2.8.0",
    "psutil": "7.2.2",
}
EXPECTED_SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
EXPECTED_MOGE_DISTRIBUTION = "actualplate-moge-v2-runtime"
EXPECTED_MOGE_VERSION = "2.0.0+actualplate.7ff472d"


def _require_version(distribution: str, expected: str) -> str:
    installed = importlib.metadata.version(distribution)
    if "+" in expected:
        matches = installed == expected
    else:
        matches = installed.split("+", maxsplit=1)[0] == expected
    if not matches:
        raise RuntimeError(
            f"{distribution} version mismatch: expected {expected}, found {installed}."
        )
    return installed


def _verify_sam2_source() -> str:
    distribution = importlib.metadata.distribution("SAM-2")
    direct_url = distribution.read_text("direct_url.json")
    if not direct_url:
        raise RuntimeError("SAM-2 installation has no VCS source metadata.")
    metadata = json.loads(direct_url)
    commit = metadata.get("vcs_info", {}).get("commit_id")
    if commit != EXPECTED_SAM2_COMMIT:
        raise RuntimeError(
            "SAM-2 source revision mismatch: "
            f"expected {EXPECTED_SAM2_COMMIT}, found {commit!r}."
        )
    return distribution.version


def main() -> int:
    import cv2
    import moderngl
    import nest_asyncio
    import numpy as np
    import psutil
    import requests
    import scipy
    import torch
    import torchvision
    import utils3d_moge as utils3d
    from fastapi import FastAPI
    from PIL import Image
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from transformers.models.grounding_dino.processing_grounding_dino import (
        GroundingDinoProcessor,
    )
    from moge.model.v2 import MoGeModel

    from vision_service.config import MOGE_MODEL_ID
    from vision_service.modules.food_analysis.inference.models import get_model_status
    from vision_service.server import launch

    for distribution, expected in EXPECTED_VERSIONS.items():
        _require_version(distribution, expected)
    sam2_version = _verify_sam2_source()
    moge_version = _require_version(EXPECTED_MOGE_DISTRIBUTION, EXPECTED_MOGE_VERSION)

    # Verify the exact Transformers methods used by detection.py and the model
    # loading methods used by models.py. The real checkpoint path is exercised
    # by verify_model_inference.py on the deployment host.
    processor_parameters = inspect.signature(
        GroundingDinoProcessor.post_process_grounded_object_detection
    ).parameters
    required_processor_parameters = {
        "outputs",
        "input_ids",
        "threshold",
        "text_threshold",
        "target_sizes",
    }
    if not required_processor_parameters.issubset(processor_parameters):
        raise RuntimeError(
            "Installed Transformers GroundingDINO post-processing API is incompatible."
        )
    if not callable(getattr(SAM2ImagePredictor, "from_pretrained", None)):
        raise RuntimeError("Pinned Meta SAM2 predictor has no from_pretrained loader.")
    if not callable(getattr(MoGeModel, "from_pretrained", None)):
        raise RuntimeError("Pinned MoGe V2 model has no from_pretrained loader.")

    # Check that the PyTorch wheel's embedded CUDA runtime matches the selected
    # official wheel index, even on CPU-only CI hosts.
    torch_build = os.environ.get(
        "VISION_TORCH_INDEX_URL",
        "https://download.pytorch.org/whl/cu126",
    ).rstrip("/").rsplit("/", maxsplit=1)[-1]
    expected_cuda = {
        "cpu": None,
        "cu126": "12.6",
        "cu130": "13.0",
        "cu132": "13.2",
    }.get(torch_build)
    if torch_build not in {"cpu", "cu126", "cu130", "cu132"}:
        raise RuntimeError(f"Unsupported PyTorch wheel build: {torch_build!r}")
    if torch.version.cuda != expected_cuda:
        raise RuntimeError(
            f"PyTorch CUDA runtime mismatch for {torch_build}: "
            f"expected {expected_cuda!r}, found {torch.version.cuda!r}."
        )

    # Exercise TorchVision's compiled operator against the installed torch ABI.
    boxes = torch.tensor(
        [[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]],
        dtype=torch.float32,
    )
    scores = torch.tensor([0.9, 0.8], dtype=torch.float32)
    kept = torchvision.ops.nms(boxes, scores, 0.5)
    if kept.tolist() != [0]:
        raise RuntimeError("TorchVision NMS native operator returned an unexpected result.")

    # Exercise OpenCV's native codec path and ensure no GUI wheel shadows it.
    test_image = np.zeros((8, 8, 3), dtype=np.uint8)
    encoded_ok, encoded = cv2.imencode(".png", test_image)
    if not encoded_ok or cv2.imdecode(encoded, cv2.IMREAD_COLOR) is None:
        raise RuntimeError("OpenCV native PNG encode/decode smoke test failed.")

    installed = {
        dist.metadata["Name"].lower().replace("_", "-")
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }
    conflicting = installed.intersection({"opencv-python", "opencv-contrib-python"})
    if conflicting:
        raise RuntimeError(
            "GUI OpenCV distributions conflict with opencv-python-headless: "
            f"{sorted(conflicting)}"
        )

    cuda_available = torch.cuda.is_available()
    cuda_runtime = torch.version.cuda or "cpu-only"
    gpu_name = None
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        probe = torch.ones(1, device="cuda") * 2
        torch.cuda.synchronize()
        if probe.item() != 2.0:
            raise RuntimeError("CUDA tensor execution failed.")

    if os.environ.get("VISION_REQUIRE_CUDA", "0").strip().lower() in {"1", "true", "yes"}:
        if not cuda_available:
            raise RuntimeError(
                "VISION_REQUIRE_CUDA is enabled, but torch.cuda.is_available() is false."
            )

    if not MOGE_MODEL_ID:
        raise RuntimeError("MOGE_MODEL_ID must be configured.")

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"TorchVision: {torchvision.__version__}")
    print(f"CUDA runtime: {cuda_runtime}")
    print(f"CUDA available: {cuda_available}")
    if gpu_name:
        print(f"GPU: {gpu_name}")
    print(f"NumPy: {np.__version__}")
    print(f"SciPy: {scipy.__version__}")
    print(f"OpenCV: {cv2.__version__} (headless)")
    print(f"Transformers: {importlib.metadata.version('transformers')}")
    print(f"GroundingDINO API: {AutoModelForZeroShotObjectDetection.__name__}, {AutoProcessor.__name__}")
    print(f"SAM2: {SAM2ImagePredictor.__name__} / {sam2_version} / {EXPECTED_SAM2_COMMIT}")
    print(f"MoGe V2: {MoGeModel.__module__} / {moge_version}")
    print(f"MoGe model ID: {MOGE_MODEL_ID}")
    print(
        f"Runtime dependencies: psutil={psutil.__version__}, "
        f"moderngl={importlib.metadata.version('moderngl')}"
    )
    print(f"Model state: {get_model_status()['state']}")
    print(
        f"Server import: {launch.__name__}; FastAPI: {FastAPI.__name__}; "
        f"PIL: {Image.__name__}; utils3d: {utils3d.__name__}; "
        f"requests: {requests.__version__}; nest_asyncio: {nest_asyncio.__name__}"
    )
    print("Pinned dependencies, model imports, TorchVision native ops and OpenCV codecs passed.")
    print("Model checkpoints were not loaded; run verify_model_inference on the deployment GPU.")
    return 0


@unittest.skipUnless(
    os.environ.get("RUN_VISION_DEPENDENCY_SMOKE") == "1",
    "Requires the separately installed Vision Service runtime environment.",
)
class VisionServiceDependencySmokeTests(unittest.TestCase):
    def test_runtime_dependencies_imports_native_ops_and_cuda(self) -> None:
        self.assertEqual(main(), 0)


if __name__ == "__main__":
    unittest.main()
