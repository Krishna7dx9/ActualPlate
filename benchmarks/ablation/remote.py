"""Remote predictions for the experimental ablation harness.

The production /detect response contains depth and masks only. Any
focal length used by an experimental volume estimator must come from
the dataset's independent camera calibration, never from MoGe output.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from benchmarks.ablation.base import Item
from benchmarks.ablation.variants import Predictions


def _decode_npz(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    with np.load(io.BytesIO(raw)) as data:
        return data["arr"]


def predictions_from_endpoint(
    item: Item,
    endpoint: str,
    timeout_s: int = 300,
) -> Predictions:
    """POST one item to /detect and decode its depth and segmentation arrays."""
    labels = item.food_label
    if not labels:
        labels = item.id.split("/", 1)[-1].replace("_", " ").strip()

    api_token = os.environ.get("VISION_API_TOKEN", "").strip()
    if not api_token:
        raise ValueError("VISION_API_TOKEN is required for the Vision Service.")

    try:
        with Image.open(item.rgb_path) as source_image:
            media_type = Image.MIME.get(source_image.format)
    except Exception as exc:
        raise ValueError("Benchmark image could not be inspected.") from exc

    if media_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise ValueError("Benchmark image format is not supported by the Vision Service.")

    data = {
        "labels": labels,
        "include_arrays": "true",
    }

    with open(item.rgb_path, "rb") as image_file:
        response = requests.post(
            endpoint,
            files={"file": (Path(item.rgb_path).name, image_file, media_type)},
            data=data,
            headers={"x-api-token": api_token},
            timeout=timeout_s,
        )

    response.raise_for_status()
    body = response.json()

    if "error" in body:
        raise ValueError(f"Vision Service /detect error: {body['error']}")
    if not isinstance(body.get("depth_map_b64"), str):
        raise KeyError("Response is missing depth_map_b64.")
    if not isinstance(body.get("image_width"), int) or body["image_width"] <= 0:
        raise ValueError("Response contains an invalid source image width.")

    depth_map = _decode_npz(body["depth_map_b64"]).astype(np.float32)
    foods = body.get("foods")
    if not isinstance(foods, list) or not foods:
        raise ValueError("Vision Service returned no detected foods.")
    if not isinstance(foods[0].get("mask_b64"), str):
        raise KeyError("Response is missing the first food's mask_b64.")

    mask = _decode_npz(foods[0]["mask_b64"]).astype(bool)
    if depth_map.ndim != 2 or mask.ndim != 2 or mask.shape != depth_map.shape:
        raise ValueError("Returned depth and mask arrays have mismatched dimensions.")

    # The endpoint downsamples arrays to a maximum side of 512 pixels.
    # Scale only an independently supplied dataset calibration to that grid.
    # No MoGe-predicted focal value is read from the production response.
    grid_scale = depth_map.shape[1] / float(body["image_width"])
    dataset_focal = item.focal_length_px
    focal_for_grid = (
        float(dataset_focal) * grid_scale
        if dataset_focal is not None
        else None
    )

    return Predictions(
        depth_map=depth_map,
        mask=mask,
        focal_length_px=focal_for_grid,
    )
