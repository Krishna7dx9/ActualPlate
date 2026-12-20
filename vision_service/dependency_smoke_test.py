"""Verify the import contract for the Vision Service runtime.

This deliberately does not download checkpoints or initialize GPU models.
Those operations are covered by the opt-in deployment inference check.
"""

from __future__ import annotations

import importlib.metadata
import sys


def main() -> int:
    import cv2
    import numpy
    import scipy
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from moge.model.v2 import MoGeModel
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from vision_service.config import MOGE_MODEL_ID
    from vision_service.modules.food_analysis.inference.models import (
        get_model_status,
    )

    # The service must use the headless OpenCV distribution only. Installing
    # both opencv-python and opencv-python-headless creates competing cv2 files.
    installed = {
        dist.metadata["Name"].lower().replace("_", "-")
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }
    conflicting = installed.intersection({"opencv-python", "opencv-contrib-python"})
    if conflicting:
        raise RuntimeError(
            "GUI OpenCV distributions are installed alongside the headless "
            f"service dependency: {sorted(conflicting)}"
        )

    if not MOGE_MODEL_ID:
        raise RuntimeError("MOGE_MODEL_ID must be configured.")

    expected_moge_distribution = "actualplate-moge-v2-runtime"
    expected_moge_version = "2.0.0+actualplate.7ff472d"
    installed_moge_version = importlib.metadata.version(
        expected_moge_distribution
    )
    if installed_moge_version != expected_moge_version:
        raise RuntimeError(
            "Unexpected MoGe runtime package version: "
            f"{installed_moge_version!r}"
        )
    if "moge" in installed:
        raise RuntimeError(
            "The upstream MoGe metapackage must not be installed; "
            "use the service-owned V2 runtime package."
        )

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"NumPy: {numpy.__version__}")
    print(f"SciPy: {scipy.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"GroundingDINO Transformers API: {AutoModelForZeroShotObjectDetection.__name__}, {AutoProcessor.__name__}")
    print(f"MoGe V2 import: {MoGeModel.__module__}")
    print(f"SAM2 predictor import: {SAM2ImagePredictor.__name__}")
    print(f"MoGe model ID: {MOGE_MODEL_ID}")
    print(f"MoGe runtime package: {installed_moge_version}")
    print(f"Initial model state: {get_model_status()['state']}")
    print("Dependency imports passed; model checkpoints were not loaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
