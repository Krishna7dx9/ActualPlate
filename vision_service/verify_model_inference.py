"""Run GroundingDINO -> SAM2 -> MoGe-2 inference on a real food photo."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from vision_service.modules.food_analysis.inference.models import (
    ensure_models_loaded,
    get_model_status,
)
from vision_service.modules.food_analysis.inference.pipeline import detect_and_measure


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        default=os.environ.get("VISION_SMOKE_TEST_IMAGE"),
        help="Path to a real food photo (or set VISION_SMOKE_TEST_IMAGE).",
    )
    parser.add_argument(
        "--labels",
        default=os.environ.get("VISION_SMOKE_TEST_LABELS", "pizza,burger,fries,food"),
        help="Comma-separated food labels for GroundingDINO.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU only for local functional debugging; omit this on deployment GPU.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.image:
        raise SystemExit("Pass --image or set VISION_SMOKE_TEST_IMAGE to a real food photo.")

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Smoke-test image does not exist: {image_path}")

    labels = [label.strip() for label in args.labels.split(",") if label.strip()]
    if not labels:
        raise ValueError("At least one non-empty food label is required.")

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is unavailable. Run on the supported GPU runtime, or pass "
            "--allow-cpu only for local functional debugging."
        )

    bundle = ensure_models_loaded()
    if bundle.device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError(f"Expected a CUDA model bundle, but initialized on {bundle.device}.")

    result = detect_and_measure(image_bytes=image_path.read_bytes(), labels=labels)
    if not result.foods:
        raise RuntimeError(
            "GroundingDINO returned no foods. Use a clear food photo and labels "
            "that describe visible items."
        )
    if result.depth_map is None:
        raise RuntimeError("MoGe-2 did not return a depth map for detected food.")
    if result.depth_map.shape != (result.image_height, result.image_width):
        raise RuntimeError("MoGe-2 depth dimensions do not match the source image.")

    valid_depth = result.depth_map[np.isfinite(result.depth_map)]
    if valid_depth.size == 0 or np.any(valid_depth <= 0):
        raise RuntimeError("MoGe-2 did not return valid positive metric depth.")
    if len(result.foods) != len(result.masks):
        raise RuntimeError("SAM2 masks do not match GroundingDINO detections.")

    for food, mask in zip(result.foods, result.masks):
        if mask.shape != (result.image_height, result.image_width) or not np.any(mask):
            raise RuntimeError(f"SAM2 returned an invalid mask for {food.label!r}.")

    if bundle.device.type == "cuda":
        torch.cuda.synchronize()
        print(f"GPU: {torch.cuda.get_device_name(bundle.device)}")
        print(
            "Peak allocated VRAM: "
            f"{torch.cuda.max_memory_allocated(bundle.device) / (1024 ** 3):.2f} GiB"
        )

    print(f"Device: {bundle.device}")
    print(f"Model state: {get_model_status()['state']}")
    print(f"Image: {image_path} ({result.image_width}x{result.image_height})")
    print(f"Labels: {labels}")
    print(f"Foods detected: {len(result.foods)}")
    for food in result.foods:
        print(
            f"- {food.label}: score={food.score:.3f}, "
            f"mask_pixels={food.mask_pixels}, depth_m={food.depth_m}"
        )
    print(
        "MoGe depth range (m): "
        f"{float(valid_depth.min()):.4f} - {float(valid_depth.max()):.4f}"
    )
    print("GroundingDINO detection, SAM2 segmentation and MoGe-2 depth inference passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
