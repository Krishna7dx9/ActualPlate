from types import SimpleNamespace
import unittest

from benchmarks.evaluation.benchmark_simplefood45 import (
    calculate_summary,
    food_labels_match,
    numeric_values,
    select_balanced_items,
)


class BenchmarkSimpleFood45Tests(unittest.TestCase):

    def test_food_labels_match_category_with_descriptive_variant(self):
        self.assertTrue(food_labels_match("plain bagel", "bagel"))
        self.assertTrue(food_labels_match("plain bagel | strawberry", "bagel"))
        self.assertTrue(food_labels_match("chicken nuggets", "chicken_nugget"))
        self.assertTrue(food_labels_match("blueberry muffins", "blueberry_muffin"))
        self.assertFalse(food_labels_match("blueberry muffin", "strawberry"))

    def test_balanced_sampling_is_deterministic(self):
        items = [
            SimpleNamespace(food_label=label, id=f"{label}-{index}")
            for label in ("bagel", "strawberry")
            for index in range(8)
        ]

        first = select_balanced_items(items, samples_per_class=3, seed=17)
        second = select_balanced_items(items, samples_per_class=3, seed=17)

        self.assertEqual([item.id for item in first], [item.id for item in second])
        self.assertEqual(
            {label: sum(item.food_label == label for item in first)
             for label in ("bagel", "strawberry")},
            {"bagel": 3, "strawberry": 3},
        )

    def test_numeric_values_keeps_zero_ape(self):
        rows = [{"ape": "0"}, {"ape": "2.5"}, {"ape": ""}, {"ape": "nan"}]

        self.assertEqual(
            numeric_values(rows, "ape", allow_zero=True),
            [0.0, 2.5],
        )

    def test_summary_separates_identification_accuracy_and_coverage(self):
        rows = [
            {
                "ground_truth_label": "bagel",
                "predicted_label": "plain bagel",
                "food_identification_correct": "0",
                "request_status": "success",
                "volume_ape_pct": "0",
                "weight_ape_pct": "2",
                "request_latency_ms": "100",
            },
            {
                "ground_truth_label": "strawberry",
                "predicted_label": "",
                "food_identification_correct": "0",
                "request_status": "no_detection",
                "volume_ape_pct": "",
                "weight_ape_pct": "",
                "request_latency_ms": "50",
            },
        ]

        summary = calculate_summary(rows, "unit_test")

        self.assertEqual(summary["food_identification_accuracy_pct"], 100.0)
        self.assertEqual(summary["food_identification_coverage_pct"], 50.0)
        self.assertEqual(summary["volume_mape_pct"], 0.0)
        self.assertEqual(summary["class_distribution"], {
            "bagel": 1,
            "strawberry": 1,
        })


if __name__ == "__main__":
    unittest.main()
