from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image

from benchmarks.ablation.simplefood45 import SimpleFood45Adapter


load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
DEFAULT_ENDPOINT = "http://127.0.0.1:8000/upload-image"

CSV_FIELDS = [
    "image",
    "ground_truth_label",
    "predicted_label",
    "food_identification_correct",
    "ground_truth_volume_cm3",
    "predicted_volume_cm3",
    "volume_ape_pct",
    "volume_status",
    "ground_truth_weight_g",
    "predicted_weight_g",
    "weight_ape_pct",
    "request_latency_ms",
    "http_status",
    "request_status",
    "error",
]


def positive_number(value):
    if isinstance(value, bool):
        return None

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return number if math.isfinite(number) and number > 0 else None


def normalize_label(value):
    if not isinstance(value, str):
        return ""
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def top_predicted_label(value):
    """Return the first prediction from the serialized top-prediction field."""
    if not isinstance(value, str):
        return ""
    return value.split(" | ", 1)[0].strip()


def canonical_food_label(value):
    """Normalize class names while allowing common descriptive variants."""
    value = top_predicted_label(value)
    tokens = []

    for token in normalize_label(value).split():
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif (
            token.endswith("s")
            and len(token) > 3
            and not token.endswith(("ss", "us", "is"))
        ):
            token = token[:-1]

        tokens.append(token)

    normalized = " ".join(tokens)

    aliases = {
        "plain bagel": "bagel",
    }

    return aliases.get(normalized, normalized)


def food_labels_match(predicted, ground_truth):
    predicted_label = canonical_food_label(predicted)
    expected_label = canonical_food_label(ground_truth)

    return bool(predicted_label and expected_label) and (
        predicted_label == expected_label
    )


def percentage_error(predicted, actual):
    predicted = positive_number(predicted)
    actual = positive_number(actual)

    if predicted is None or actual is None:
        return ""

    return abs(predicted - actual) / actual * 100


def calculate_volume(geometry):
    if not geometry:
        return None, "no_geometry"

    volumes = []

    for food in geometry:
        if not isinstance(food, dict):
            return None, "unreliable"

        if food.get("volume_status") != "valid":
            return None, "unreliable"

        volume = positive_number(food.get("volume_cm3"))
        if volume is None:
            return None, "unreliable"

        volumes.append(volume)

    return math.fsum(volumes), "valid"


def calculate_mass(vlm_output, geometry, volume_status):
    """Reproduce the Backend's volume × density mass calculation."""

    if volume_status != "valid" or not vlm_output:
        return None

    volumes_by_label = defaultdict(list)

    for food in geometry:
        label = food.get("label")
        volume = positive_number(food.get("volume_cm3"))

        if not isinstance(label, str) or volume is None:
            return None

        volumes_by_label[label.strip().lower()].append(volume)

    masses = []

    for food in vlm_output:
        if not isinstance(food, dict):
            return None

        query = food.get("search_query")
        density = positive_number(food.get("density_g_cm3"))

        if not isinstance(query, str) or density is None:
            return None

        matching_volumes = volumes_by_label.get(query.strip().lower())

        if not matching_volumes:
            return None

        masses.append(math.fsum(matching_volumes) * density)

    total_mass = math.fsum(masses)

    return total_mass if math.isfinite(total_mass) and total_mass > 0 else None


def select_balanced_items(items, samples_per_class, seed=42):
    """Select a deterministic, equally sized sample from each food class."""
    if samples_per_class <= 0:
        raise ValueError("samples_per_class must be greater than zero.")

    items_by_label = defaultdict(list)

    for item in items:
        if item.food_label:
            items_by_label[item.food_label].append(item)

    rng = random.Random(seed)
    selected = []

    for label in sorted(items_by_label):
        class_items = items_by_label[label]
        selected.extend(
            rng.sample(class_items, min(samples_per_class, len(class_items)))
        )

    return selected


def load_existing_results(path):
    if not path.exists():
        return {}

    with open(path, newline="", encoding="utf-8") as file:
        results = {
            row["image"]: row
            for row in csv.DictReader(file)
            if row.get("image")
        }

    # Recalculate this derived field so resumed runs use the current evaluator.
    for row in results.values():
        row["food_identification_correct"] = int(
            food_labels_match(
                row.get("predicted_label"),
                row.get("ground_truth_label"),
            )
        )

    return results


def save_results(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for image in sorted(results):
            writer.writerow(results[image])


def run_request(item, endpoint, timeout):
    started = time.perf_counter()

    row = {
        "image": item.rgb_path.name,
        "ground_truth_label": item.food_label,
        "predicted_label": "",
        "food_identification_correct": 0,
        "ground_truth_volume_cm3": item.gt_volume_cm3,
        "predicted_volume_cm3": "",
        "volume_ape_pct": "",
        "volume_status": "not_evaluated",
        "ground_truth_weight_g": item.gt_weight_g or "",
        "predicted_weight_g": "",
        "weight_ape_pct": "",
        "request_latency_ms": "",
        "http_status": "",
        "request_status": "failed",
        "error": "",
    }

    try:
        with Image.open(item.rgb_path) as image:
            media_type = Image.MIME.get(image.format)

        if media_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise ValueError(f"Unsupported image format: {media_type}")

        with open(item.rgb_path, "rb") as image_file:
            response = requests.post(
                endpoint,
                files={
                    "file": (item.rgb_path.name, image_file, media_type)
                },
                timeout=(10, timeout),
            )

        row["http_status"] = response.status_code

        response.raise_for_status()
        payload = response.json()

        if not isinstance(payload, dict):
            raise ValueError("Backend response must be a JSON object.")

        if payload.get("error"):
            row["request_status"] = "no_detection"
            row["error"] = str(payload["error"])[:300]
            return row

        vlm_output = payload.get("vlm_output")
        geometry = payload.get("geometry")

        if not isinstance(vlm_output, list) or not isinstance(geometry, list):
            raise ValueError("Backend response does not match the expected contract.")

        predicted_labels = [
            food.get("search_query", "")
            for food in vlm_output
            if isinstance(food, dict)
        ]

        predicted_label = predicted_labels[0] if predicted_labels else ""
        row["predicted_label"] = " | ".join(predicted_labels)

        row["food_identification_correct"] = int(
            food_labels_match(predicted_label, item.food_label)
        )

        if not predicted_label:
            row["request_status"] = "no_detection"
            row["error"] = "No food predictions returned."
            return row

        predicted_volume, volume_status = calculate_volume(geometry)

        row["volume_status"] = volume_status

        if predicted_volume is not None:
            row["predicted_volume_cm3"] = predicted_volume
            row["volume_ape_pct"] = percentage_error(
                predicted_volume,
                item.gt_volume_cm3,
            )

        predicted_mass = calculate_mass(
            vlm_output,
            geometry,
            volume_status,
        )

        if predicted_mass is not None:
            row["predicted_weight_g"] = predicted_mass
            row["weight_ape_pct"] = percentage_error(
                predicted_mass,
                item.gt_weight_g,
            )

        row["request_status"] = "success"

    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else ""
        row["http_status"] = status
        row["request_status"] = "http_error"
        row["error"] = f"HTTP {status}"

    except Exception as exc:
        row["request_status"] = "failed"
        row["error"] = str(exc)[:300]

    finally:
        row["request_latency_ms"] = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

    return row


def numeric_values(rows, field, allow_zero=False):
    values = []

    for row in rows:
        raw_value = row.get(field)

        if isinstance(raw_value, bool):
            continue

        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            continue

        if math.isfinite(value) and (
            value >= 0 if allow_zero else value > 0
        ):
            values.append(value)

    return values


def calculate_summary(rows, run_name):
    total = len(rows)

    volume_errors = numeric_values(rows, "volume_ape_pct", allow_zero=True)
    weight_errors = numeric_values(rows, "weight_ape_pct", allow_zero=True)
    latencies = numeric_values(rows, "request_latency_ms")

    def mean(values):
        return round(float(np.mean(values)), 2) if values else None

    def percentile(values, p):
        return round(float(np.percentile(values, p)), 2) if values else None

    identified_rows = [
        row for row in rows
        if isinstance(row.get("predicted_label"), str)
        and row["predicted_label"].strip()
    ]
    correct_food = sum(
        food_labels_match(
            row.get("predicted_label"),
            row.get("ground_truth_label"),
        )
        for row in identified_rows
    )

    class_distribution = defaultdict(int)
    for row in rows:
        label = row.get("ground_truth_label")
        if label:
            class_distribution[label] += 1

    summary = {
        "run_name": run_name,
        "total_images": total,
        "successful_requests": sum(
            row["request_status"] == "success" for row in rows
        ),
        "no_detection": sum(
            row["request_status"] == "no_detection" for row in rows
        ),
        "failed_requests": sum(
            row["request_status"] in {"failed", "http_error"}
            for row in rows
        ),
        "food_identification_predictions": len(identified_rows),
        "food_identification_accuracy_pct": round(
            correct_food / len(identified_rows) * 100, 2
        ) if identified_rows else None,
        "food_identification_coverage_pct": round(
            len(identified_rows) / total * 100, 2
        ) if total else None,
        "class_distribution": dict(sorted(class_distribution.items())),
        "volume_mape_pct": mean(volume_errors),
        "volume_coverage_pct": round(
            len(volume_errors) / total * 100, 2
        ) if total else None,
        "weight_mape_pct": mean(weight_errors),
        "weight_coverage_pct": round(
            len(weight_errors) / total * 100, 2
        ) if total else None,
        "latency_ms": {
            "mean": mean(latencies),
            "p50": percentile(latencies, 50),
            "p90": percentile(latencies, 90),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": max(latencies) if latencies else None,
        },
    }

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="gemini_3_8_flash")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--samples-per-class",
        type=int,
        help="Select this many images per food class using deterministic sampling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used with --samples-per-class (default: 42).",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--timeout", type=float, default=360)

    args = parser.parse_args()

    if args.limit is not None and args.samples_per_class is not None:
        parser.error("Use either --limit or --samples-per-class, not both.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero.")
    if args.samples_per_class is not None and args.samples_per_class <= 0:
        parser.error("--samples-per-class must be greater than zero.")

    run_name = re.sub(r"[^a-zA-Z0-9_-]", "_", args.run_name)
    output_path = RESULTS_DIR / f"simplefood45_{run_name}.csv"

    adapter = SimpleFood45Adapter()

    if args.samples_per_class is not None:
        all_items = adapter.load_items()
        items = select_balanced_items(
            all_items,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
        )
    else:
        items = adapter.load_items(limit=args.limit)

    results = load_existing_results(output_path) if args.resume else {}

    print(f"Dataset: {adapter.name}")
    print(f"Images loaded: {len(items)}")
    class_distribution = defaultdict(int)
    for item in items:
        class_distribution[item.food_label] += 1
    print(
        "Class distribution: "
        + ", ".join(
            f"{label}={count}"
            for label, count in sorted(class_distribution.items())
        )
    )
    print(f"Endpoint: {args.endpoint}")
    print(f"Run name: {run_name}")
    print(f"Results: {output_path}")
    print()

    for index, item in enumerate(items, 1):
        image_name = item.rgb_path.name

        if args.resume and results.get(image_name, {}).get(
            "request_status"
        ) in {"success", "no_detection"}:
            continue

        print(
            f"[{index}/{len(items)}] "
            f"{image_name} ({item.food_label})",
            end=" ",
            flush=True,
        )

        row = run_request(item, args.endpoint, args.timeout)
        results[image_name] = row

        save_results(output_path, results)

        print(
            f"| status={row['request_status']}"
            f" | volume={row['volume_status']}"
            f" | latency={row['request_latency_ms']} ms"
        )

    ordered_rows = [
        results[item.rgb_path.name]
        for item in items
        if item.rgb_path.name in results
    ]

    summary = calculate_summary(ordered_rows, run_name)
    summary_path = output_path.with_suffix(".summary.json")

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nBENCHMARK SUMMARY")
    print(json.dumps(summary, indent=2))
    print(f"\nCSV: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()