import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.error_analysis import confidence_breakdown, frame_count_breakdown
from scripts.evaluate import bootstrap_top1_ci
from scripts.summarize_ablation import baseline_metrics
from scripts.tune_fusion import score_predictions, tune_weights


class EvaluationToolTests(unittest.TestCase):
    def test_bootstrap_top1_interval_is_reproducible_and_contains_accuracy(self):
        labels = np.asarray([0, 1, 2, 3])
        predictions = np.asarray([0, 1, 0, 3])
        first = bootstrap_top1_ci(labels, predictions, seed=17, replicates=200)
        second = bootstrap_top1_ci(labels, predictions, seed=17, replicates=200)

        self.assertEqual(first, second)
        self.assertEqual(first["replicates"], 200)
        self.assertLessEqual(first["lower"], 0.75)
        self.assertGreaterEqual(first["upper"], 0.75)

    def test_tuning_selects_weights_on_complementary_validation_predictions(self):
        labels = np.asarray([0, 1])
        probabilities = [
            np.asarray([[0.9, 0.1], [0.9, 0.1]]),
            np.asarray([[0.9, 0.1], [0.1, 0.9]]),
            np.asarray([[0.1, 0.9], [0.1, 0.9]]),
        ]

        result = tune_weights(labels, probabilities)

        self.assertEqual(result["metrics"]["top1"], 1.0)
        self.assertAlmostEqual(float(result["weights"].sum()), 1.0)
        self.assertEqual(score_predictions(labels, probabilities[1])[0]["top1"], 1.0)

    def test_error_buckets_include_requested_boundaries(self):
        rows = [
            {"frame_count": "15", "class_id": "0", "prediction": "1", "confidence": "0.29"},
            {"frame_count": "16", "class_id": "0", "prediction": "0", "confidence": "0.30"},
            {"frame_count": "32", "class_id": "1", "prediction": "0", "confidence": "0.60"},
            {"frame_count": "33", "class_id": "1", "prediction": "1", "confidence": "0.61"},
        ]

        frame_counts, unavailable = frame_count_breakdown(rows)
        confidence = confidence_breakdown(rows)

        self.assertEqual(unavailable, 0)
        self.assertEqual([item["samples"] for item in frame_counts], [1, 2, 1])
        self.assertEqual([item["errors"] for item in frame_counts], [1, 1, 0])
        self.assertEqual([item["samples"] for item in confidence], [1, 2, 1])
        self.assertEqual([item["errors"] for item in confidence], [1, 1, 0])

    def test_baselines_use_train_majority_and_test_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["class_id", "split"])
                writer.writeheader()
                writer.writerows([
                    {"class_id": 2, "split": "train"},
                    {"class_id": 2, "split": "train"},
                    {"class_id": 1, "split": "train"},
                    {"class_id": 2, "split": "test"},
                    {"class_id": 1, "split": "test"},
                ])

            result = baseline_metrics(manifest, num_classes=4)

        self.assertEqual(result["majority_train_class"], 2)
        self.assertEqual(result["majority_top1"], 0.5)
        self.assertEqual(result["random_top1"], 0.25)
        self.assertEqual(result["random_top5"], 1.0)


if __name__ == "__main__":
    unittest.main()
