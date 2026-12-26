import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from PIL import Image

from benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch import (
    MODEL_ID,
    PROVIDER_ID,
    SYSTEM_PROMPT,
    build_batch_payload,
    build_vision_scale_map,
    collect_batch_results,
    extract_chat_result,
    load_annotated_manifest,
    parse_food_predictions,
    resolve_dataset_image_path,
    submit_batch,
)


class GeminiSimpleFood45BatchTests(unittest.TestCase):
    def test_batch_payload_uses_gemini_flash_and_verified_dataset_url_layout(self):
        payload = build_batch_payload(
            [
                {"file_name": "20230927_102352.jpg"},
                {"file_name": "20230927_102353.jpg"},
            ]
        )

        self.assertEqual(MODEL_ID, "google/gemini-3.8-flash")
        self.assertNotIn(":batch", payload["model"])
        self.assertEqual(payload["model"], MODEL_ID)
        self.assertEqual(payload["provider"], {"only": [PROVIDER_ID]})
        self.assertNotIn("allow_fallbacks", payload["provider"])
        self.assertEqual(payload["endpoint"], "/v1/chat/completions")
        self.assertEqual(len(payload["requests"]), 2)
        request = payload["requests"][0]
        self.assertEqual(request["custom_id"], "simplefood45-0001-20230927_102352")
        content = request["body"]["messages"][0]["content"]
        self.assertEqual(content[0]["text"], SYSTEM_PROMPT)
        self.assertEqual(
            content[1]["image_url"]["url"],
            "https://huggingface.co/datasets/purdueviperlab/"
            "SimpleFood45/resolve/main/data/20230927_102352.jpg",
        )

    def test_manifest_image_path_is_portable_and_rejects_path_traversal(self):
        dataset_root = Path("dataset-copy")

        self.assertEqual(
            resolve_dataset_image_path(dataset_root, "sample.jpg"),
            dataset_root / "ordered_dataset" / "sample.jpg",
        )
        with self.assertRaisesRegex(ValueError, "filename"):
            resolve_dataset_image_path(dataset_root, "../outside.jpg")

    def test_vision_scale_map_matches_backend_contract(self):
        scale_map = build_vision_scale_map([
            {
                "search_query": "Bagel",
                "density_g_cm3": 0.8,
                "estimated_diameter_cm": 10,
                "estimated_thickness_cm": 4,
            }
        ])

        self.assertEqual(
            scale_map,
            {"bagel": {"thickness": 4.0, "diameter": 10.0}},
        )

    def test_parser_accepts_original_four_field_contract(self):
        predictions = parse_food_predictions(
            '[{"search_query":"bagel","density_g_cm3":0.8,'
            '"estimated_diameter_cm":10,"estimated_thickness_cm":4}]'
        )

        self.assertEqual(
            predictions,
            [{
                "search_query": "bagel",
                "density_g_cm3": 0.8,
                "estimated_diameter_cm": 10.0,
                "estimated_thickness_cm": 4.0,
            }],
        )

    def test_parser_rejects_invalid_or_missing_required_fields(self):
        self.assertEqual(parse_food_predictions("not json"), [])
        self.assertEqual(
            parse_food_predictions(
                '[{"search_query":"bagel","density_g_cm3":0}]'
            ),
            [],
        )

    def test_result_parser_preserves_provider_error_and_usage(self):
        predictions, error, usage = extract_chat_result({
            "response": {
                "status_code": 200,
                "body": {
                    "choices": [{
                        "message": {
                            "content": (
                                '[{"search_query":"apple","density_g_cm3":1.0,'
                                '"estimated_diameter_cm":7,"estimated_thickness_cm":6}]'
                            )
                        }
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                },
            }
        })

        self.assertIsNone(error)
        self.assertEqual(predictions[0]["search_query"], "apple")
        self.assertEqual(usage["prompt_tokens"], 100)

    def test_manifest_uses_only_complete_annotations_and_checks_all_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_root = root / "ordered_dataset"
            metadata_root = root / "data"
            image_root.mkdir()
            metadata_root.mkdir()

            for name in ("annotated.jpg", "unannotated.jpg"):
                Image.new("RGB", (8, 8)).save(image_root / name)

            metadata_path = metadata_root / "metadata.csv"
            with metadata_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "file_name", "label", "weight_g", "volume_ml", "energy_kcal"
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "file_name": "annotated.jpg",
                    "label": "bagel",
                    "weight_g": "95",
                    "volume_ml": "290",
                    "energy_kcal": "250",
                })
                writer.writerow({
                    "file_name": "unannotated.jpg",
                    "label": "",
                    "weight_g": "",
                    "volume_ml": "",
                    "energy_kcal": "",
                })

            manifest = load_annotated_manifest(
                root,
                expected_total=2,
                expected_annotated=1,
            )

            self.assertEqual(len(manifest), 1)
            self.assertEqual(manifest[0]["file_name"], "annotated.jpg")
            self.assertEqual(manifest[0]["weight_g"], 95.0)
            self.assertEqual(manifest[0]["volume_ml"], 290.0)

    def test_ambiguous_submission_failure_locks_run_against_duplicate_submit(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / "run.json").write_text(
                json.dumps({"status": "prepared", "batch_id": None}),
                encoding="utf-8",
            )
            (run_dir / "batch_request.json").write_text(
                json.dumps({"model": MODEL_ID, "requests": []}),
                encoding="utf-8",
            )

            with (
                patch(
                    "benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch.api_headers",
                    return_value={},
                ),
                patch(
                    "benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch.requests.post",
                    side_effect=requests.Timeout("response lost"),
                ) as submit_request,
            ):
                with self.assertRaisesRegex(RuntimeError, "outcome is unknown"):
                    submit_batch(run_dir)

                state = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(state["status"], "submission_unknown")

                with self.assertRaisesRegex(ValueError, "Only a prepared run"):
                    submit_batch(run_dir)

            self.assertEqual(submit_request.call_count, 1)

    def test_collection_records_missing_result_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / "run.json").write_text(
                json.dumps({
                    "batch_id": "batch-smoke",
                    "status": "completed",
                    "collection_cursor": None,
                    "collection_complete": False,
                }),
                encoding="utf-8",
            )
            (run_dir / "manifest.json").write_text(
                json.dumps({
                    "items": [
                        {"custom_id": "image-1"},
                        {"custom_id": "image-2"},
                    ]
                }),
                encoding="utf-8",
            )

            response = Mock()
            response.status_code = 200
            response.ok = True
            response.json.return_value = {
                "data": [{"custom_id": "image-1", "response": {"status_code": 200}}],
                "has_more": False,
                "next_cursor": None,
            }

            with (
                patch(
                    "benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch.api_headers",
                    return_value={},
                ),
                patch(
                    "benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch.requests.get",
                    return_value=response,
                ),
            ):
                collect_batch_results(run_dir)

            state = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertTrue(state["collection_complete"])
            self.assertEqual(state["collected_result_count"], 1)
            self.assertEqual(state["missing_result_count"], 1)

    def test_collection_retries_results_while_batch_is_settling(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / "run.json").write_text(
                json.dumps({
                    "batch_id": "batch-smoke",
                    "status": "completed",
                    "collection_cursor": None,
                    "collection_complete": False,
                }),
                encoding="utf-8",
            )
            (run_dir / "manifest.json").write_text(
                json.dumps({"items": [{"custom_id": "image-1"}]}),
                encoding="utf-8",
            )

            settling_response = Mock()
            settling_response.status_code = 409
            settling_response.headers = {}

            completed_response = Mock()
            completed_response.status_code = 200
            completed_response.ok = True
            completed_response.json.return_value = {
                "data": [{"custom_id": "image-1", "response": {"status_code": 200}}],
                "has_more": False,
                "next_cursor": None,
            }

            with (
                patch(
                    "benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch.api_headers",
                    return_value={},
                ),
                patch(
                    "benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch.requests.get",
                    side_effect=[settling_response, completed_response],
                ) as get_results,
                patch("benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch.time.sleep"),
            ):
                collect_batch_results(run_dir)

            self.assertEqual(get_results.call_count, 2)
            state = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertTrue(state["collection_complete"])
            self.assertEqual(state["missing_result_count"], 0)

    def test_collection_rejects_unknown_custom_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / "run.json").write_text(
                json.dumps({
                    "batch_id": "batch-smoke",
                    "status": "completed",
                    "collection_cursor": None,
                    "collection_complete": False,
                }),
                encoding="utf-8",
            )
            (run_dir / "manifest.json").write_text(
                json.dumps({"items": [{"custom_id": "expected-image"}]}),
                encoding="utf-8",
            )

            response = Mock()
            response.status_code = 200
            response.ok = True
            response.json.return_value = {
                "data": [{"custom_id": "unexpected-image"}],
                "has_more": False,
                "next_cursor": None,
            }

            with (
                patch(
                    "benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch.api_headers",
                    return_value={},
                ),
                patch(
                    "benchmarks.evaluation.gemini_3_8_flash_simplefood45_batch.requests.get",
                    return_value=response,
                ),
            ):
                with self.assertRaisesRegex(ValueError, "unknown custom_id"):
                    collect_batch_results(run_dir)

    def test_manifest_rejects_partial_ground_truth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "ordered_dataset").mkdir()
            (root / "data").mkdir()
            Image.new("RGB", (8, 8)).save(root / "ordered_dataset" / "partial.jpg")

            with (root / "data" / "metadata.csv").open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "file_name", "label", "weight_g", "volume_ml", "energy_kcal"
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "file_name": "partial.jpg",
                    "label": "bagel",
                    "weight_g": "95",
                    "volume_ml": "",
                    "energy_kcal": "",
                })

            with self.assertRaisesRegex(ValueError, "partial"):
                load_annotated_manifest(
                    root,
                    expected_total=1,
                    expected_annotated=1,
                )


if __name__ == "__main__":
    unittest.main()
