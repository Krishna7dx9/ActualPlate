"""Compare predicted and ground-truth depth using dataset camera calibration.

This diagnostic intentionally does not compare MoGe-predicted focal lengths:
the production API no longer exposes a guessed focal value, and there is no
reliable per-photo camera calibration for general user uploads.

The MetaFood3D adapter supplies camera_angle_x in transforms.json, from which
this diagnostic derives the dataset's known focal length. Both depth inputs
are evaluated with that same independent calibration.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from benchmarks.ablation.depth_quality import PREDICTORS
from vision_service.inference.volume import estimate_volume_cm3


RESULTS_DIR = Path(__file__).resolve().parent / "results"
COMBOS = [
    "A_pred_depth_gt_mask_dataset_focal",
    "B_gt_depth_gt_mask_dataset_focal",
]


def _safe_call(depth, mask, focal):
    """Call the experimental volume estimator; return (result, error)."""
    try:
        return estimate_volume_cm3(depth, mask, focal, return_debug=True), None
    except Exception as exc:
        return None, str(exc)


def run(dataset: str, predictor_name: str, limit: int | None):
    if dataset != "metafood3d":
        raise ValueError("This diagnostic requires MetaFood3D camera calibration.")

    from benchmarks.ablation.metafood3d import MetaFood3DAdapter

    adapter = MetaFood3DAdapter()
    predictor = PREDICTORS[predictor_name]
    items = adapter.load_items(limit=limit)
    rows = []

    for index, item in enumerate(items, 1):
        print(f"[{index}/{len(items)}] {item.id}", flush=True)

        if item.gt_depth_map is None or item.gt_mask is None:
            print("    skipped: no GT depth or mask")
            continue
        if (
            item.focal_length_px is None
            or not np.isfinite(float(item.focal_length_px))
            or float(item.focal_length_px) <= 0
        ):
            print("    skipped: no valid dataset camera calibration")
            continue

        dataset_focal = float(item.focal_length_px)
        gt_volume = float(item.gt_volume_cm3)

        try:
            predicted_depth, _unused_predictor_focal = predictor(item)
        except Exception as exc:
            print(f"    predictor failed: {exc}")
            continue

        gt_depth = np.asarray(item.gt_depth_map, dtype=np.float32)
        gt_mask = np.asarray(item.gt_mask, dtype=bool)
        if (
            gt_depth.ndim != 2
            or gt_mask.shape != gt_depth.shape
            or predicted_depth.ndim != 2
        ):
            print("    skipped: predicted depth, GT depth and mask must be 2D and shape-compatible")
            continue

        with Image.open(item.rgb_path) as source_image:
            source_width = source_image.width
        if source_width <= 0:
            print("    skipped: invalid source image width")
            continue

        # The endpoint downsamples arrays to a maximum side of 512. Resize the
        # predicted map to the GT grid and scale the dataset focal to that same
        # grid before comparing either depth source.
        target_height, target_width = gt_depth.shape
        if predicted_depth.shape != gt_depth.shape:
            predicted_depth = cv2.resize(
                np.asarray(predicted_depth, dtype=np.float32),
                (target_width, target_height),
                interpolation=cv2.INTER_LINEAR,
            )
        focal_on_gt_grid = dataset_focal * target_width / float(source_width)

        combo_inputs = {
            COMBOS[0]: (predicted_depth, gt_mask, focal_on_gt_grid),
            COMBOS[1]: (gt_depth, gt_mask, focal_on_gt_grid),
        }
        row = {
            "item_id": item.id,
            "gt_volume_cm3": gt_volume,
            "dataset_focal_px": dataset_focal,
        }

        for name, (depth, mask, focal) in combo_inputs.items():
            result, error = _safe_call(depth, mask, focal)
            if result is None:
                for field in (
                    "volume_cm3",
                    "ratio",
                    "support_inliers",
                    "support_ratio",
                    "food_z_median",
                    "surface_ray_distance_median",
                    "plane_ray_distance_median",
                    "height_median",
                    "valid_volume_pixels",
                ):
                    row[f"{name}__{field}"] = ""
                row[f"{name}__error"] = error
                continue

            debug = result.get("_debug", {})
            row[f"{name}__volume_cm3"] = result["volume_cm3"]
            row[f"{name}__ratio"] = (
                result["volume_cm3"] / gt_volume if gt_volume > 0 else ""
            )
            row[f"{name}__support_inliers"] = result["support_inliers"]
            row[f"{name}__support_ratio"] = result["support_ratio"]
            row[f"{name}__food_z_median"] = debug.get("food_z_median", "")
            row[f"{name}__surface_ray_distance_median"] = debug.get(
                "surface_ray_distance_median", ""
            )
            row[f"{name}__plane_ray_distance_median"] = debug.get(
                "plane_ray_distance_median", ""
            )
            row[f"{name}__height_median"] = debug.get("height_median", "")
            row[f"{name}__valid_volume_pixels"] = result["valid_volume_pixels"]
            row[f"{name}__error"] = ""

        rows.append(row)
        ratios = [
            (
                f"{row[f'{name}__ratio']:.2f}"
                if row.get(f"{name}__ratio", "") != ""
                else "ERR"
            )
            for name in COMBOS
        ]
        print(f"    ratios predicted/GT depth: {ratios[0]} / {ratios[1]}")

    return rows


def write_csv(rows, path: Path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows):
    print()
    print("=" * 70)
    print("DEPTH / VOLUME DIAGNOSTIC SUMMARY")
    print("=" * 70)
    print(f"Items: {len(rows)}")
    for name in COMBOS:
        ratios = [
            row[f"{name}__ratio"]
            for row in rows
            if row.get(f"{name}__ratio", "") != ""
        ]
        median = float(np.median(ratios)) if ratios else float("nan")
        print(f"  {name:<55} median ratio = {median:.4f}")
    print()
    print("Both combinations use the same dataset-derived camera calibration.")
    print("No model-predicted or assumed focal length is used.")
    print("=" * 70)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="formula_diagnostic")
    parser.add_argument("--dataset", required=True, choices=["metafood3d"])
    parser.add_argument("--predictor", default="remote", choices=list(PREDICTORS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    rows = run(args.dataset, args.predictor, args.limit)
    if not rows:
        print("No rows. Nothing to write.")
        return 1

    if args.output:
        output_path = Path(args.output)
    else:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_path = RESULTS_DIR / f"formula_diagnostic_{args.dataset}_{timestamp}.csv"

    write_csv(rows, output_path)
    print(f"\nCSV written to: {output_path}")
    print_summary(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
