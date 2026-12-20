"""
Formula-free check of MoGe-2 metric depth on real food photos.

For each image:

  1. Send the image to Vision Service /detect and receive MoGe depth (metres) and a segmentation mask.
  2. Measure w_px = the bagel's pixel width (horizontal extent of
     the mask at its widest row).
  3. Compute Z_implied = f_px * D_bagel_m / w_px.
     D_bagel is the physical diameter of a typical bagel. The
     SimpleFood45 bagels are ~10 cm. This is a fixed prior, not
     measured from the image.
  4. Read Z_MoGe = median of MoGe-2's depth values inside
     the mask.
  5. Compare. If MoGe-2 is accurate, |Z_MoGe - Z_implied|
     / Z_implied should be small (the spread comes from bagel
     size variation, calibration uncertainty, and edge effects).

No ray-plane formula is involved. This is a consistency check between
MoGe-2 depth, a physical-size prior and an independently supplied
calibration. A mismatch does not isolate one cause: food-size variation,
camera calibration, segmentation and depth scale can all contribute.

Requires a live Vision Service endpoint and an independently calibrated focal length.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from benchmarks.ablation.remote import predictions_from_endpoint
from benchmarks.ablation.simplefood45 import SimpleFood45Adapter


# Known bagel diameter. The SimpleFood45 bagels are all the same
# physical object, ~10 cm across. If a different food class is
# tested, change this.
D_BAGEL_M = 0.10

TOLERANCE = 0.15  # 15 percent agreement threshold


def mask_width(mask: np.ndarray) -> int:
    """Return the widest horizontal run of True pixels in the mask."""
    row_counts = mask.sum(axis=1)
    if row_counts.size == 0 or row_counts.max() == 0:
        return 0
    return int(row_counts.max())


def check_one(item, endpoint, focal_px):
    preds = predictions_from_endpoint(item, endpoint, timeout_s=300)
    depth = preds.depth_map
    mask = preds.mask
    valid_mask = mask & np.isfinite(depth) & (depth > 0)
    valid_food_depth = depth[valid_mask]
    if valid_food_depth.size < 100:
        return None

    w_px = mask_width(valid_mask)
    if w_px < 10:
        return None

    with Image.open(item.rgb_path) as source_image:
        source_width = source_image.width
    if source_width <= 0:
        raise ValueError("Source image width is invalid.")

    focal_for_grid = float(focal_px) * depth.shape[1] / source_width
    z_implied = focal_for_grid * D_BAGEL_M / w_px
    z_moge = float(np.median(valid_food_depth))

    rel_err = abs(z_moge - z_implied) / z_implied

    return {
        "item_id": item.id,
        "f_px": float(focal_px),
        "w_px": int(w_px),
        "z_implied_m": float(z_implied),
        "z_moge_m": float(z_moge),
        "rel_err": float(rel_err),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check metric depth against a physical-size prior and an independently calibrated focal length.")
    parser.add_argument("--focal-px", type=float, required=True, help="Independently calibrated focal length in original-image pixels.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.focal_px) or args.focal_px <= 0:
        parser.error("--focal-px must be positive and finite")

    endpoint = os.environ.get("VISION_INFERENCE_ENDPOINT", "").strip()
    if not endpoint:
        print("Set VISION_INFERENCE_ENDPOINT in .env or the environment.")
        sys.exit(1)
    if not endpoint.endswith("/detect"):
        endpoint = endpoint.rstrip("/") + "/detect"

    print("=" * 72)
    print("FORMULA-FREE MOGE-2 CHECK")
    print("=" * 72)
    print(f"  endpoint: {endpoint}")
    print(f"  D_bagel prior: {D_BAGEL_M*100:.1f} cm")
    print(f"  supplied calibration: {args.focal_px:.1f} px (original image grid)")
    print(f"  tolerance:    +/- {TOLERANCE*100:.0f}%")
    print()

    adapter = SimpleFood45Adapter()
    items = adapter.load_items(limit=5, category="bagel")

    print(f"  items to check: {len(items)}")
    print()

    results = []
    for i, item in enumerate(items, 1):
        print(f"[{i}/{len(items)}] {item.id}", flush=True)
        try:
            r = check_one(item, endpoint, args.focal_px)
        except Exception as exc:
            print(f"    failed: {exc}")
            continue
        if r is None:
            print(f"    skipped: mask too small or unusable")
            continue
        results.append(r)
        print(
            f"    f_px={r['f_px']:.1f}  w_px={r['w_px']}  "
            f"Z_implied={r['z_implied_m']:.3f} m  "
            f"Z_MoGe={r['z_moge_m']:.3f} m  "
            f"err={r['rel_err']*100:.1f}%"
        )

    print()
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    if not results:
        print("  no items processed")
        return

    errors = [r["rel_err"] for r in results]
    n_ok = sum(1 for e in errors if e <= TOLERANCE)
    n_bad = sum(1 for e in errors if e > TOLERANCE)

    print(f"  items:      {len(results)}")
    print(f"  within 15%: {n_ok}")
    print(f"  over 15%:   {n_bad}")
    print(f"  median rel err: {np.median(errors)*100:.1f}%")
    print(f"  min / max err:  {min(errors)*100:.1f}% / {max(errors)*100:.1f}%")

    print()
    if n_ok >= len(results) - 1:
        print("  [CONSISTENT] MoGe-2 depth agrees with this size-prior check")
        print("              within the selected tolerance on this sample.")
        print("              This does not establish overall depth accuracy.")
    elif n_bad >= len(results) - 1:
        print("  [DIVERGENT] MoGe-2 depth disagrees with this size-prior check")
        print("              on this sample. Inspect calibration, food-size")
        print("              assumptions, segmentation and depth scale.")
    else:
        print("  [MIXED] MoGe-2 agrees on some items, disagrees on others.")
        print("          Inspect the per-item lines above.")


if __name__ == "__main__":
    main()