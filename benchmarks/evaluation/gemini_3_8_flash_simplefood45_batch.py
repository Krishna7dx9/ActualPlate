from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse

import requests
from dotenv import load_dotenv
from PIL import Image

from backend.app.modules.food_analysis.contracts import (
    is_positive_finite_number,
    normalize_food_label,
    optional_positive_finite_number,
)
from benchmarks.evaluation.benchmark_simplefood45 import (
    calculate_mass,
    calculate_volume,
    food_labels_match,
    percentage_error,
)


MODEL_ID = "google/gemini-3.8-flash"
PROVIDER_ID = "google-vertex"
BATCH_API_BASE = "https://openrouter.ai/api/v1"
CHAT_COMPLETIONS_ENDPOINT = "/v1/chat/completions"
IMAGE_URL_BASE = (
    "https://huggingface.co/datasets/purdueviperlab/"
    "SimpleFood45/resolve/main/data"
)
EXPECTED_METADATA_ROWS = 513
EXPECTED_ANNOTATED_ROWS = 420
MAX_TOKENS = 800
FINAL_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}

# Recovered from backend/app/integrations/food_recognition.py at
# commit 7309de321aaa434566b09a0bfb8249e212a7cb39. This is the prompt
# used by the pre-refactor OpenRouter food-recognition implementation.
SYSTEM_PROMPT = """\
You are an expert food scientist analyzing a photo.
Return ONLY a JSON array of objects. Do not include markdown.

Extract exactly four fields:
1. "search_query": The simplest name of the food.
2. "density_g_cm3": Estimated density.
3. "estimated_diameter_cm": The maximum physical width/diameter of the food in cm.
4. "estimated_thickness_cm": The physical height/thickness of the food in cm.

Example Output:
[{"search_query": "bagel", "density_g_cm3": 0.8, "estimated_diameter_cm": 10.0, "estimated_thickness_cm": 4.0}]
"""

EVALUATION_FIELDS = [
    "image", "custom_id", "ground_truth_label", "predicted_label",
    "food_identification_correct", "ground_truth_volume_cm3",
    "predicted_volume_cm3", "volume_ape_pct", "volume_status",
    "ground_truth_weight_g", "predicted_weight_g", "weight_ape_pct",
    "gemini_status", "gemini_error", "geometry_status", "geometry_error",
    "geometry_latency_ms", "prompt_tokens", "completion_tokens", "total_tokens",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive_ground_truth(value: object, field: str, image_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{image_name}: invalid {field}.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{image_name}: {field} must be positive and finite.")
    return number


def load_annotated_manifest(
    dataset_root: Path,
    *,
    expected_total: int | None = EXPECTED_METADATA_ROWS,
    expected_annotated: int | None = EXPECTED_ANNOTATED_ROWS,
) -> list[dict]:
    metadata_path = dataset_root / "data" / "metadata.csv"
    image_root = dataset_root / "ordered_dataset"

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Official metadata file not found: {metadata_path}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_root}")

    required_columns = {"file_name", "label", "weight_g", "volume_ml", "energy_kcal"}
    with metadata_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "metadata.csv is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )
        source_rows = list(reader)

    if expected_total is not None and len(source_rows) != expected_total:
        raise ValueError(
            f"Expected {expected_total} metadata rows, found {len(source_rows)}."
        )

    seen_names: set[str] = set()
    annotated: list[dict] = []

    for row_number, row in enumerate(source_rows, start=2):
        image_name = (row.get("file_name") or "").strip()
        if not image_name or Path(image_name).name != image_name:
            raise ValueError(f"metadata.csv row {row_number} has an invalid file_name.")
        if image_name in seen_names:
            raise ValueError(f"Duplicate image in metadata.csv: {image_name}")
        seen_names.add(image_name)

        image_path = image_root / image_name
        if not image_path.is_file():
            raise FileNotFoundError(f"Dataset image is missing: {image_path}")

        values = [
            (row.get(field) or "").strip()
            for field in ("label", "weight_g", "volume_ml", "energy_kcal")
        ]
        populated_count = sum(bool(value) for value in values)
        if populated_count == 0:
            continue
        if populated_count != len(values):
            raise ValueError(
                f"{image_name}: annotation is partial; expected all four "
                "ground-truth fields or none."
            )

        label = normalize_food_label(row["label"])
        if label is None:
            raise ValueError(f"{image_name}: invalid ground-truth label.")

        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(f"{image_name}: invalid or unreadable image.") from exc

        annotated.append(
            {
                "file_name": image_name,
                "label": label,
                "weight_g": positive_ground_truth(row["weight_g"], "weight_g", image_name),
                "volume_ml": positive_ground_truth(row["volume_ml"], "volume_ml", image_name),
                "energy_kcal": positive_ground_truth(
                    row["energy_kcal"], "energy_kcal", image_name
                ),
            }
        )

    if expected_annotated is not None and len(annotated) != expected_annotated:
        raise ValueError(
            f"Expected {expected_annotated} fully annotated images, "
            f"found {len(annotated)}."
        )
    return annotated


def build_image_url(file_name: str, image_url_base: str = IMAGE_URL_BASE) -> str:
    return f"{image_url_base.rstrip('/')}/{quote(file_name, safe='')}"


def resolve_dataset_image_path(dataset_root: Path, file_name: str) -> Path:
    if not file_name or Path(file_name).name != file_name:
        raise ValueError("Manifest contains an invalid image filename.")
    return dataset_root / "ordered_dataset" / file_name


def build_vision_scale_map(predictions: list[dict]) -> dict:
    scale_map = {}
    for food in predictions:
        if not isinstance(food, dict):
            raise ValueError("Gemini returned an invalid food record.")
        label = normalize_food_label(food.get("search_query"))
        if label is None:
            raise ValueError("Gemini returned an invalid food label.")
        scale_map[label.lower()] = {
            "thickness": optional_positive_finite_number(
                food.get("estimated_thickness_cm")
            ),
            "diameter": optional_positive_finite_number(
                food.get("estimated_diameter_cm")
            ),
        }
    return scale_map


def build_batch_payload(
    manifest: list[dict],
    *,
    image_url_base: str = IMAGE_URL_BASE,
) -> dict:
    requests_payload = []
    for index, item in enumerate(manifest, start=1):
        image_name = item["file_name"]
        requests_payload.append(
            {
                "custom_id": f"simplefood45-{index:04d}-{Path(image_name).stem}",
                "body": {
                    "max_tokens": MAX_TOKENS,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": SYSTEM_PROMPT},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": build_image_url(image_name, image_url_base)
                                    },
                                },
                            ],
                        }
                    ],
                },
            }
        )

    return {
        "endpoint": CHAT_COMPLETIONS_ENDPOINT,
        "model": MODEL_ID,
        "provider": {
            "only": [PROVIDER_ID],
            "allow_fallbacks": False,
        },
        "completion_window": "24h",
        "requests": requests_payload,
    }


def validate_public_image_url(url: str, *, timeout: float = 30) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Image URL must be public HTTPS: {url}")

    with requests.get(
        url,
        headers={"Range": "bytes=0-15"},
        stream=True,
        allow_redirects=True,
        timeout=timeout,
    ) as response:
        response.raise_for_status()
        if urlparse(response.url).scheme != "https":
            raise ValueError(f"Image URL redirected to a non-HTTPS URL: {url}")
        content_type = (response.headers.get("Content-Type") or "").lower()
        first_bytes = response.raw.read(3)
        if not first_bytes.startswith(b"\xff\xd8\xff"):
            raise ValueError(
                "Image URL did not return JPEG bytes "
                f"(content-type={content_type or 'unknown'}): {url}"
            )


def prepare_run(
    dataset_root: Path,
    output_root: Path,
    run_id: str,
    image_url_base: str,
    image_limit: int | None = None,
) -> Path:
    manifest = load_annotated_manifest(dataset_root)
    if image_limit is not None:
        if image_limit <= 0:
            raise ValueError("image_limit must be greater than zero.")
        manifest = manifest[:image_limit]
    payload = build_batch_payload(manifest, image_url_base=image_url_base)

    # Validate representative images from the start, middle and end before
    # creating a paid batch that references the full manifest.
    sample_indexes = sorted({0, len(manifest) // 2, len(manifest) - 1})
    for index in sample_indexes:
        validate_public_image_url(
            build_image_url(manifest[index]["file_name"], image_url_base)
        )

    run_dir = output_root / run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Run directory already exists: {run_dir}. Choose a new --run-id."
        )
    run_dir.mkdir(parents=True)

    manifest_with_ids = [
        {
            **item,
            "custom_id": request_item["custom_id"],
            "image_url": build_image_url(item["file_name"], image_url_base),
        }
        for item, request_item in zip(manifest, payload["requests"], strict=True)
    ]
    metadata_path = dataset_root / "data" / "metadata.csv"
    run_state = {
        "run_id": run_id,
        "dataset": "SimpleFood45",
        "dataset_metadata": "data/metadata.csv",
        "dataset_metadata_sha256": sha256_file(metadata_path),
        "image_count": len(manifest),
        "model": MODEL_ID,
        "provider": PROVIDER_ID,
        "endpoint": CHAT_COMPLETIONS_ENDPOINT,
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "max_tokens": MAX_TOKENS,
        "prepared_at": utc_now(),
        "dataset_root": str(dataset_root.resolve()),
        "status": "prepared",
        "batch_id": None,
        "collection_cursor": None,
        "collection_complete": False,
    }
    write_json(run_dir / "manifest.json", {"items": manifest_with_ids})
    write_json(run_dir / "batch_request.json", payload)
    write_json(run_dir / "run.json", run_state)
    return run_dir


def api_headers() -> dict[str, str]:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured.")
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def error_message(response: requests.Response) -> str:
    try:
        body = response.json()
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"])
    except ValueError:
        pass
    return response.text[:500]


def submit_batch(run_dir: Path) -> dict:
    state = read_json(run_dir / "run.json")
    if state.get("batch_id"):
        raise ValueError(
            f"This run already has batch ID {state['batch_id']}; refusing duplicate submission."
        )
    if state.get("status") != "prepared":
        raise ValueError("Only a prepared run can be submitted.")

    payload = read_json(run_dir / "batch_request.json")
    headers = api_headers()

    # Persist an attempt before making the paid request. If the client process
    # loses the response after OpenRouter accepts the batch, a rerun must not
    # silently submit a second copy.
    state.update(
        {
            "status": "submitting",
            "submission_attempted_at": utc_now(),
        }
    )
    write_json(run_dir / "run.json", state)

    try:
        response = requests.post(
            f"{BATCH_API_BASE}/batches",
            headers=headers,
            json=payload,
            timeout=(15, 120),
        )
    except requests.RequestException as exc:
        state.update(
            {
                "status": "submission_unknown",
                "submission_error": type(exc).__name__,
                "submission_error_at": utc_now(),
            }
        )
        write_json(run_dir / "run.json", state)
        raise RuntimeError(
            "Batch submission outcome is unknown. Check OpenRouter before "
            "creating a new run; this run is locked against duplicate submission."
        ) from exc

    if response.status_code != 202:
        if response.status_code >= 500:
            state.update(
                {
                    "status": "submission_unknown",
                    "submission_error": f"HTTP {response.status_code}",
                    "submission_error_at": utc_now(),
                }
            )
        else:
            state.update(
                {
                    "status": "submission_rejected",
                    "submission_error": f"HTTP {response.status_code}: {error_message(response)}",
                    "submission_error_at": utc_now(),
                }
            )
        write_json(run_dir / "run.json", state)
        raise RuntimeError(
            f"OpenRouter batch submission did not return HTTP 202 "
            f"({response.status_code}): {error_message(response)}"
        )

    try:
        batch = response.json()
    except ValueError as exc:
        state.update(
            {
                "status": "submission_unknown",
                "submission_error": "Accepted response was not valid JSON",
                "submission_error_at": utc_now(),
            }
        )
        write_json(run_dir / "run.json", state)
        raise RuntimeError(
            "OpenRouter returned HTTP 202 without readable batch metadata. "
            "Check OpenRouter before creating a new run."
        ) from exc

    batch_id = batch.get("id") if isinstance(batch, dict) else None
    if not isinstance(batch_id, str) or not batch_id:
        state.update(
            {
                "status": "submission_unknown",
                "submission_error": "Accepted response did not contain a batch ID",
                "submission_error_at": utc_now(),
            }
        )
        write_json(run_dir / "run.json", state)
        raise RuntimeError(
            "OpenRouter accepted the request without returning a usable batch ID. "
            "Check OpenRouter before creating a new run."
        )

    state.update(
        {
            "batch_id": batch_id,
            "status": batch.get("status", "validating"),
            "submitted_at": utc_now(),
            "submitted_at_epoch": time.time(),
            "provider_assigned": batch.get("provider"),
        }
    )
    write_json(run_dir / "run.json", state)
    write_json(run_dir / "batch_submission.json", batch)
    return batch


def fetch_batch_status(batch_id: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", batch_id):
        raise ValueError("Invalid OpenRouter batch ID.")
    response = requests.get(
        f"{BATCH_API_BASE}/batches/{batch_id}",
        headers=api_headers(),
        timeout=(15, 60),
    )
    if not response.ok:
        raise RuntimeError(
            f"Unable to read batch status ({response.status_code}): "
            f"{error_message(response)}"
        )
    return response.json()


def update_batch_status(run_dir: Path) -> dict:
    state = read_json(run_dir / "run.json")
    batch_id = state.get("batch_id")
    if not batch_id:
        raise ValueError("No batch ID is recorded for this run.")

    batch = fetch_batch_status(batch_id)
    state["status"] = batch.get("status", state.get("status"))
    state["provider_assigned"] = batch.get("provider", state.get("provider_assigned"))
    state["request_counts"] = batch.get("request_counts")
    state["finalized_at"] = batch.get("finalized_at")
    if state["status"] in FINAL_BATCH_STATUSES and not state["finalized_at"]:
        state["finalized_at"] = time.time()
    state["last_status_check_at"] = utc_now()
    write_json(run_dir / "run.json", state)
    write_json(run_dir / "batch_status.json", batch)
    return batch


def wait_for_batch(
    run_dir: Path,
    *,
    poll_interval_seconds: float = 60,
    max_wait_hours: float = 96,
) -> dict:
    if poll_interval_seconds <= 0 or max_wait_hours <= 0:
        raise ValueError("Polling interval and timeout must be positive.")

    deadline = time.monotonic() + max_wait_hours * 3600
    while True:
        batch = update_batch_status(run_dir)
        status = batch.get("status")
        counts = batch.get("request_counts") or {}
        print(
            f"status={status} completed={counts.get('completed', 0)} "
            f"failed={counts.get('failed', 0)} total={counts.get('total', 0)}",
            flush=True,
        )
        if status in FINAL_BATCH_STATUSES:
            if status != "completed":
                error = batch.get("error") or {}
                raise RuntimeError(
                    f"OpenRouter batch ended as {status}: "
                    f"{error.get('message', 'no provider error details')}"
                )
            return batch
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Batch is still running. Re-run the wait command to resume polling."
            )
        time.sleep(min(poll_interval_seconds, max(1, deadline - time.monotonic())))


def collect_batch_results(run_dir: Path) -> int:
    state = read_json(run_dir / "run.json")
    batch_id = state.get("batch_id")
    if not batch_id:
        raise ValueError("No batch ID is recorded for this run.")
    if state.get("status") != "completed":
        raise ValueError("Run the wait command and confirm status=completed before collecting.")

    results_path = run_dir / "batch_results.json"
    existing = read_json(results_path) if results_path.exists() else {}
    manifest = read_json(run_dir / "manifest.json").get("items")
    if not isinstance(manifest, list):
        raise ValueError("Run manifest does not contain an items array.")
    expected_custom_ids = {
        item.get("custom_id")
        for item in manifest
        if isinstance(item, dict) and isinstance(item.get("custom_id"), str)
    }
    if len(expected_custom_ids) != len(manifest):
        raise ValueError("Run manifest contains missing or duplicate custom IDs.")
    cursor = state.get("collection_cursor")
    collected_this_call = 0
    transient_retries = 0
    max_transient_retries = 5

    while True:
        params: dict[str, str | int] = {"limit": 500}
        if cursor:
            params["cursor"] = cursor

        response = requests.get(
            f"{BATCH_API_BASE}/batches/{batch_id}/results",
            headers=api_headers(),
            params=params,
            timeout=(15, 120),
        )
        if response.status_code == 409 or response.status_code == 429 or response.status_code >= 500:
            if transient_retries >= max_transient_retries:
                raise RuntimeError(
                    f"OpenRouter results endpoint remained unavailable "
                    f"({response.status_code}) after {max_transient_retries} retries; "
                    "re-run collect to resume from the saved cursor."
                )
            transient_retries += 1
            retry_after = response.headers.get("Retry-After")
            if response.status_code == 409:
                delay_seconds = min(10 * transient_retries, 60)
            elif retry_after:
                try:
                    delay_seconds = min(max(float(retry_after), 1), 300)
                except ValueError:
                    delay_seconds = 5
            else:
                delay_seconds = 30 if response.status_code == 429 else 5
            time.sleep(delay_seconds)
            continue
        if not response.ok:
            raise RuntimeError(
                f"Unable to collect batch results ({response.status_code}): "
                f"{error_message(response)}"
            )

        transient_retries = 0
        page = response.json()
        if not isinstance(page, dict):
            raise ValueError("OpenRouter results page must be a JSON object.")
        rows = page.get("data")
        if not isinstance(rows, list):
            raise ValueError("OpenRouter results page does not contain a data array.")

        for result in rows:
            custom_id = result.get("custom_id") if isinstance(result, dict) else None
            if not isinstance(custom_id, str) or not custom_id:
                raise ValueError("OpenRouter returned a result without custom_id.")
            if custom_id not in expected_custom_ids:
                raise ValueError(
                    f"OpenRouter returned an unknown custom_id: {custom_id}"
                )
            existing[custom_id] = result
            collected_this_call += 1

        write_json(results_path, existing)
        next_cursor = page.get("next_cursor")
        has_more = bool(page.get("has_more"))
        state["collection_cursor"] = next_cursor if has_more else None
        state["collection_complete"] = not has_more
        state["collected_result_count"] = len(existing)
        state["missing_result_count"] = len(expected_custom_ids - set(existing))
        state["last_collection_at"] = utc_now()
        write_json(run_dir / "run.json", state)

        if has_more and not next_cursor:
            raise ValueError(
                "OpenRouter indicated more results but did not return next_cursor."
            )
        if not has_more:
            break
        cursor = next_cursor

    return collected_this_call


def strip_json_fences(value: str) -> str:
    cleaned = re.sub(r"^\x60{3}(?:json)?\s*", "", value.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s*\x60{3}$", "", cleaned)


def parse_food_predictions(content: object) -> list[dict]:
    if not isinstance(content, str) or not content.strip():
        return []
    try:
        parsed = json.loads(strip_json_fences(content))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []

    valid: list[dict] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        query = normalize_food_label(item.get("search_query"))
        density = item.get("density_g_cm3")
        if query is None or not is_positive_finite_number(density):
            continue
        valid.append(
            {
                "search_query": query,
                "density_g_cm3": float(density),
                "estimated_diameter_cm": optional_positive_finite_number(
                    item.get("estimated_diameter_cm")
                ),
                "estimated_thickness_cm": optional_positive_finite_number(
                    item.get("estimated_thickness_cm")
                ),
            }
        )
    return valid


def extract_chat_result(result: dict) -> tuple[list[dict], str | None, dict]:
    if result.get("error"):
        error = result["error"]
        if isinstance(error, dict):
            return [], str(error.get("message") or error), {}
        return [], str(error), {}

    response = result.get("response")
    if not isinstance(response, dict):
        return [], "Missing response object.", {}

    status_code = response.get("status_code")
    if not isinstance(status_code, int) or not 200 <= status_code < 300:
        return [], f"Gemini request returned HTTP {status_code}.", {}

    body = response.get("body")
    if not isinstance(body, dict):
        return [], "Missing Chat Completions response body.", {}

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return [], "Gemini returned no completion choices.", body.get("usage") or {}

    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )

    predictions = parse_food_predictions(content)
    if not predictions:
        return [], "Gemini response did not contain valid food predictions.", body.get("usage") or {}
    return predictions, None, body.get("usage") or {}


def save_evaluation_rows(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=EVALUATION_FIELDS)
        writer.writeheader()
        for image_name in sorted(rows):
            writer.writerow(rows[image_name])
    temporary.replace(path)


def load_evaluation_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        return {
            row["image"]: row
            for row in csv.DictReader(file)
            if row.get("image")
        }


def calculate_batch_summary(rows: list[dict], state: dict) -> dict:
    total = len(rows)

    def values(field: str) -> list[float]:
        result = []
        for row in rows:
            try:
                value = float(row.get(field, ""))
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(value) and value >= 0:
                result.append(value)
        return result

    def mean(items: list[float]) -> float | None:
        return round(math.fsum(items) / len(items), 4) if items else None

    def percentile(items: list[float], percent: float) -> float | None:
        if not items:
            return None
        ordered = sorted(items)
        position = (len(ordered) - 1) * percent / 100
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return round(ordered[lower], 2)
        return round(
            ordered[lower] * (upper - position)
            + ordered[upper] * (position - lower),
            2,
        )

    predictions = [row for row in rows if row["predicted_label"]]
    correct = sum(int(row["food_identification_correct"]) for row in predictions)
    volume_absolute_errors = [
        abs(float(row["predicted_volume_cm3"]) - float(row["ground_truth_volume_cm3"]))
        for row in rows
        if row["predicted_volume_cm3"] != ""
    ]
    weight_absolute_errors = [
        abs(float(row["predicted_weight_g"]) - float(row["ground_truth_weight_g"]))
        for row in rows
        if row["predicted_weight_g"] != ""
    ]
    volume_apes = values("volume_ape_pct")
    weight_apes = values("weight_ape_pct")
    geometry_latencies = values("geometry_latency_ms")

    try:
        batch_duration = (
            float(state["finalized_at"]) - float(state["submitted_at_epoch"])
        )
    except (KeyError, TypeError, ValueError):
        batch_duration = None

    return {
        "dataset": "SimpleFood45",
        "model": MODEL_ID,
        "provider": state.get("provider_assigned") or PROVIDER_ID,
        "total_images": total,
        "gemini_valid_predictions": len(predictions),
        "gemini_prediction_coverage_pct": round(
            len(predictions) / total * 100, 2
        ) if total else None,
        "food_identification_correct": correct,
        "food_identification_accuracy_pct": round(
            correct / len(predictions) * 100, 2
        ) if predictions else None,
        "volume_valid_predictions": len(volume_apes),
        "volume_coverage_pct": round(
            len(volume_apes) / total * 100, 2
        ) if total else None,
        "volume_mae_cm3": mean(volume_absolute_errors),
        "volume_mape_pct": mean(volume_apes),
        "weight_valid_predictions": len(weight_apes),
        "weight_coverage_pct": round(
            len(weight_apes) / total * 100, 2
        ) if total else None,
        "weight_mae_g": mean(weight_absolute_errors),
        "weight_mape_pct": mean(weight_apes),
        "geometry_completed": sum(
            row["geometry_status"] == "completed" for row in rows
        ),
        "geometry_failed": sum(
            row["geometry_status"] == "failed" for row in rows
        ),
        "geometry_latency_ms": {
            "mean": mean(geometry_latencies),
            "p50": percentile(geometry_latencies, 50),
            "p90": percentile(geometry_latencies, 90),
            "p95": percentile(geometry_latencies, 95),
            "p99": percentile(geometry_latencies, 99),
            "max": max(geometry_latencies) if geometry_latencies else None,
        },
        "batch_wall_clock_seconds": round(batch_duration, 2)
        if batch_duration is not None else None,
        "request_counts": state.get("request_counts"),
        "batch_result_count": state.get("collected_result_count"),
        "missing_batch_result_count": state.get("missing_result_count"),
        "gemini_failed_count": sum(row["gemini_status"] == "failed" for row in rows),
        "gemini_missing_result_count": sum(
            row["gemini_status"] == "missing_result" for row in rows
        ),
        "prompt_sha256": state.get("prompt_sha256"),
        "dataset_metadata_sha256": state.get("dataset_metadata_sha256"),
    }


def replay_predictions(
    run_dir: Path,
    dataset_root: Path | None = None,
) -> dict:
    state = read_json(run_dir / "run.json")
    if not state.get("collection_complete"):
        raise ValueError("Collect all batch results before replaying predictions.")

    configured_dataset_root = dataset_root or Path(state["dataset_root"])
    dataset_root = configured_dataset_root.expanduser()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    raw_results = read_json(run_dir / "batch_results.json")
    manifest = read_json(run_dir / "manifest.json")["items"]
    existing_rows = load_evaluation_rows(run_dir / "evaluation.csv")

    # Use the Vision Service client directly. Importing the production food
    # analysis service would also initialize the Gemma/OpenRouter provider,
    # although this benchmark already has cached Gemini predictions.
    from backend.app.integrations.vision_service_client import VisionServiceClient

    vision_client = VisionServiceClient()

    for index, item in enumerate(manifest, start=1):
        image_name = item["file_name"]
        previous = existing_rows.get(image_name)
        if previous and previous.get("geometry_status") in {
            "completed",
            "gemini_failed",
            "invalid_prediction",
        }:
            continue

        result = raw_results.get(item["custom_id"])
        base_row = {
            "image": image_name,
            "custom_id": item["custom_id"],
            "ground_truth_label": item["label"],
            "predicted_label": "",
            "food_identification_correct": 0,
            "ground_truth_volume_cm3": item["volume_ml"],
            "predicted_volume_cm3": "",
            "volume_ape_pct": "",
            "volume_status": "not_evaluated",
            "ground_truth_weight_g": item["weight_g"],
            "predicted_weight_g": "",
            "weight_ape_pct": "",
            "gemini_status": "missing_result",
            "gemini_error": "",
            "geometry_status": "failed",
            "geometry_error": "",
            "geometry_latency_ms": "",
            "prompt_tokens": "",
            "completion_tokens": "",
            "total_tokens": "",
        }

        if result is None:
            base_row["gemini_error"] = "No result returned for custom_id."
            base_row["geometry_status"] = "gemini_failed"
            existing_rows[image_name] = base_row
            save_evaluation_rows(run_dir / "evaluation.csv", existing_rows)
            continue

        predictions, error, usage = extract_chat_result(result)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            base_row[key] = usage.get(key, "")

        if error:
            base_row["gemini_status"] = "failed"
            base_row["gemini_error"] = error[:400]
            base_row["geometry_status"] = "gemini_failed"
            existing_rows[image_name] = base_row
            save_evaluation_rows(run_dir / "evaluation.csv", existing_rows)
            continue

        predicted_labels = [food["search_query"] for food in predictions]
        base_row["gemini_status"] = "success"
        base_row["predicted_label"] = " | ".join(predicted_labels)
        base_row["food_identification_correct"] = int(
            food_labels_match(predicted_labels[0], item["label"])
        )

        local_path = resolve_dataset_image_path(dataset_root, item["file_name"])
        try:
            with Image.open(local_path) as image:
                media_type = Image.MIME.get(image.format)
            if media_type not in {"image/jpeg", "image/png", "image/webp"}:
                raise ValueError(f"Unsupported image media type: {media_type}")

            image_bytes = local_path.read_bytes()
            started = time.perf_counter()
            labels = [food["search_query"].strip() for food in predictions]
            scale_map = build_vision_scale_map(predictions)
            detections = vision_client.detect(
                image_bytes=image_bytes,
                labels=labels,
                media_type=media_type,
                scale_map=scale_map,
            )
            geometry_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            geometry = detections.get("foods", [])
            predicted_volume, volume_status = calculate_volume(geometry)
            predicted_mass = calculate_mass(predictions, geometry, volume_status)

            base_row["geometry_status"] = "completed"
            base_row["geometry_latency_ms"] = geometry_latency_ms
            base_row["volume_status"] = volume_status
            if predicted_volume is not None:
                base_row["predicted_volume_cm3"] = predicted_volume
                base_row["volume_ape_pct"] = percentage_error(
                    predicted_volume, item["volume_ml"]
                )
            if predicted_mass is not None:
                base_row["predicted_weight_g"] = predicted_mass
                base_row["weight_ape_pct"] = percentage_error(
                    predicted_mass, item["weight_g"]
                )
        except Exception as exc:
            base_row["geometry_status"] = "failed"
            base_row["geometry_error"] = str(exc)[:400]

        existing_rows[image_name] = base_row
        save_evaluation_rows(run_dir / "evaluation.csv", existing_rows)
        print(
            f"[{index}/{len(manifest)}] {image_name} "
            f"Gemini={base_row['gemini_status']} "
            f"geometry={base_row['geometry_status']} "
            f"volume={base_row['volume_status']}",
            flush=True,
        )

    ordered_rows = [
        existing_rows[item["file_name"]]
        for item in manifest
        if item["file_name"] in existing_rows
    ]
    summary = calculate_batch_summary(ordered_rows, state)
    write_json(run_dir / "summary.json", summary)
    return summary


def add_run_directory_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-dir", type=Path, required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gemini 3.8 Flash Batch benchmark for annotated SimpleFood45."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare",
        help="Validate the 420-row manifest and generate a dry-run batch payload.",
    )
    prepare.add_argument(
        "--dataset-root",
        type=Path,
        default=Path.home() / "Downloads" / "simple_food_45",
    )
    prepare.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results"
        / "gemini_3_8_flash_simplefood45",
    )
    prepare.add_argument("--run-id", default=None)
    prepare.add_argument(
        "--limit",
        type=int,
        help="Prepare only the first N annotated images for a smoke batch. "
        "Omit to prepare all 420 images.",
    )
    prepare.add_argument("--image-url-base", default=IMAGE_URL_BASE)

    submit = commands.add_parser("submit", help="Submit a prepared batch to OpenRouter.")
    add_run_directory_argument(submit)

    status = commands.add_parser("status", help="Read the current OpenRouter batch status.")
    add_run_directory_argument(status)

    wait = commands.add_parser("wait", help="Poll until the batch reaches a terminal status.")
    add_run_directory_argument(wait)
    wait.add_argument("--poll-interval-seconds", type=float, default=60)
    wait.add_argument("--max-wait-hours", type=float, default=96)

    collect = commands.add_parser("collect", help="Collect and persist paginated batch results.")
    add_run_directory_argument(collect)

    replay = commands.add_parser(
        "replay",
        help="Replay cached Gemini predictions through the existing Vision Service.",
    )
    add_run_directory_argument(replay)
    replay.add_argument(
        "--dataset-root",
        type=Path,
        help="Override the dataset root saved during prepare (useful when replaying "
        "the run on another machine, such as Kaggle).",
    )
    return parser


def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()

    if args.command == "prepare":
        run_id = args.run_id or (
            "simplefood45-gemini38-"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        )
        run_dir = prepare_run(
            args.dataset_root.expanduser(),
            args.output_root.expanduser(),
            run_id,
            args.image_url_base,
            image_limit=args.limit,
        )
        prepared_count = len(read_json(run_dir / "manifest.json")["items"])
        print(f"Prepared {prepared_count} Gemini requests.")
        print(f"Run directory: {run_dir}")
        print(f"Payload: {run_dir / 'batch_request.json'}")
        print("No paid inference request was submitted.")
        return

    if args.command == "submit":
        batch = submit_batch(args.run_dir)
        print(f"Submitted batch: {batch['id']}")
        print(f"Status: {batch.get('status')}")
        return

    if args.command == "status":
        batch = update_batch_status(args.run_dir)
        print(json.dumps(batch, indent=2))
        return

    if args.command == "wait":
        batch = wait_for_batch(
            args.run_dir,
            poll_interval_seconds=args.poll_interval_seconds,
            max_wait_hours=args.max_wait_hours,
        )
        print(f"Batch completed: {batch.get('id')}")
        return

    if args.command == "collect":
        count = collect_batch_results(args.run_dir)
        state = read_json(args.run_dir / "run.json")
        print(
            f"Collected {count} result rows in this invocation; "
            f"{state.get('collected_result_count', 0)} unique results saved."
        )
        return

    if args.command == "replay":
        summary = replay_predictions(args.run_dir, dataset_root=args.dataset_root)
        print(json.dumps(summary, indent=2))
        print(f"Evaluation CSV: {args.run_dir / 'evaluation.csv'}")
        print(f"Summary JSON: {args.run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
