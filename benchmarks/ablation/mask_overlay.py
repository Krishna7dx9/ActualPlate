"""
Fetch one SimpleFood45 image through /detect, overlay the mask,
print mask and image dimensions. Used to decide whether SAM2's
mask covers the bagel or the plate.
"""

import base64
import io
import os
from pathlib import Path

import numpy as np
import requests
from PIL import Image

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def decode_npz(b64: str) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(b64)))["arr"]


def main():
    endpoint = os.environ.get("VISION_INFERENCE_ENDPOINT", "").strip()
    if not endpoint:
        print("VISION_INFERENCE_ENDPOINT not set")
        return
    url = endpoint.rstrip("/") + "/detect"

    jpg = (Path.home() / "Downloads" / "simple_food_45"
           / "ordered_dataset" / "20230927_102352.jpg")
    print(f"  image: {jpg}")

    api_token = os.environ.get("VISION_API_TOKEN", "").strip()
    if not api_token:
        raise ValueError("VISION_API_TOKEN is required for the Vision Service.")

    with open(jpg, "rb") as f:
        r = requests.post(
            url,
            files={"file": (jpg.name, f, "image/jpeg")},
            data={"labels": "bagel", "include_arrays": "true"},
            headers={"x-api-token": api_token},
            timeout=300,
        )
    r.raise_for_status()
    body = r.json()

    depth = decode_npz(body["depth_map_b64"]).astype(np.float32)
    mask = decode_npz(body["foods"][0]["mask_b64"]).astype(bool)
    print(f"  depth shape: {depth.shape}")

    h, w = mask.shape
    ys, xs = np.where(mask)
    if len(xs) == 0:
        print("  mask is empty")
        return

    bbox_w = int(xs.max() - xs.min() + 1)
    bbox_h = int(ys.max() - ys.min() + 1)
    print(f"  mask pixels: {int(mask.sum())}")
    print(f"  mask bbox:   {bbox_w} x {bbox_h}  (W x H in mask coords)")
    print(f"  image shape: {w} x {h}")

    valid_food_depth = depth[mask]
    valid_food_depth = valid_food_depth[np.isfinite(valid_food_depth) & (valid_food_depth > 0)]
    if valid_food_depth.size == 0:
        print("  no valid depth pixels overlap the food mask")
        return
    z_med = float(np.median(valid_food_depth))
    print(f"  depth median inside mask: {z_med:.4f} m")

    # Overlay.
    img = Image.open(jpg).convert("RGB").resize((w, h))
    arr = np.array(img).copy()
    arr[mask] = (arr[mask] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
    out = Path.home() / "Downloads" / "bagel_mask_overlay.png"
    Image.fromarray(arr).save(out)
    print(f"  overlay saved: {out}")


if __name__ == "__main__":
    main()