"""Microsoft MoGe-2 model loading adapter."""

from __future__ import annotations

from typing import Any

import torch


def load_moge_model(model_id: str, device: torch.device) -> Any:
    """Load the configured MoGe V2 model on the selected device."""
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(model_id)
    model.to(device)
    model.eval()
    return model
