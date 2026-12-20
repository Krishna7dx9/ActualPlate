"""GroundingDINO model loading adapter.

Keep Transformers-specific imports and construction details behind this
provider. Model lifecycle, caching and readiness stay in inference.models.
"""

from __future__ import annotations

from typing import Any

import torch


def load_grounding_dino(model_id: str, device: torch.device) -> tuple[Any, Any]:
    """Load the configured GroundingDINO processor and model."""
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model.to(device)
    model.eval()
    return processor, model
