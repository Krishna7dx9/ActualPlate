"""Opt-in real checkpoint smoke test for a configured Vision Service host.

Run only on the target deployment host after installing dependencies:
    python -m vision_service.verify_model_inference

This downloads/loads all configured models and runs one synthetic image
through the actual MoGe depth stage. It verifies model startup and tensor
contracts, not food detection accuracy or nutrition accuracy.
"""

from __future__ import annotations

import numpy as np

from vision_service.modules.food_analysis.inference.models import (
    ensure_models_loaded,
    get_model_status,
)
from vision_service.modules.food_analysis.inference.stages.depth_estimation import (
    estimate_depth,
)


def main() -> int:
    bundle = ensure_models_loaded()
    height, width = 384, 512
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    image[:, :, 2] = 127

    estimate = estimate_depth(
        image=image,
        model=bundle.moge_model,
        device=bundle.device,
    )
    depth = estimate.depth_map

    if depth.shape != (height, width):
        raise RuntimeError(
            f"MoGe returned {depth.shape}; expected {(height, width)}."
        )
    if np.isinf(depth).any():
        raise RuntimeError("MoGe depth contains infinite values.")
    valid = np.isfinite(depth)
    if not valid.any():
        raise RuntimeError("MoGe produced no valid depth pixels.")
    if not (depth[valid] > 0).all():
        raise RuntimeError("MoGe produced non-positive valid depth values.")

    print(f"Model state: {get_model_status()['state']}")
    print(f"Device: {bundle.device}")
    print(f"Image shape: {(height, width, 3)}")
    print(f"Depth shape: {depth.shape}")
    print(f"Valid depth pixels: {int(valid.sum())}/{depth.size}")
    print(
        "Valid depth range (m): "
        f"{float(depth[valid].min()):.4f} - {float(depth[valid].max()):.4f}"
    )
    print("Real checkpoint load and MoGe inference passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
