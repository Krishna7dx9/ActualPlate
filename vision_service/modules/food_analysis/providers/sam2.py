"""Official Meta SAM2 predictor loading adapter."""

from __future__ import annotations

from typing import Any

import torch


def load_sam2_predictor(model_id: str, device: torch.device) -> Any:
    """Load the official SAM2 predictor on the explicitly selected device."""
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor.from_pretrained(
        model_id,
        device=str(device),
    )
    sam_model = getattr(predictor, "model", None)
    if sam_model is None:
        raise RuntimeError("SAM2 predictor did not expose its underlying model.")

    sam_model.to(device)
    sam_model.eval()
    return predictor
