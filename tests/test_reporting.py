"""Local report roundtrips and grouped uncertainty use aligned identities."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from earbud_swallowing.reporting import bootstrap_intervals, read_predictions, save_evaluation
from test_data import dataset_fixture


class ReportingTests(unittest.TestCase):
    def test_reports_and_prediction_roundtrip_preserve_estimator_decisions(self):
        data = dataset_fixture()
        probabilities = np.tile([0.2, 0.3, 0.5], (len(data), 1))
        predictions = data.labels.copy()
        with tempfile.TemporaryDirectory() as directory:
            result = save_evaluation(data, probabilities, directory, bootstrap_replicates=10, predictions=predictions)
            self.assertEqual(result["classification"]["accuracy"], 1.0)
            loaded, decisions = read_predictions(data, Path(directory) / "predictions.csv", return_predictions=True)
            np.testing.assert_array_equal(loaded, probabilities)
            np.testing.assert_array_equal(decisions, predictions)
            document = json.loads((Path(directory) / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(document["confidence_intervals"]["accuracy"]["ci_low"], 1.0)
            path = Path(directory) / "predictions.csv"
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                fields = reader.fieldnames
                rows = list(reader)
            rows[0]["participant_id"] = "different_participant"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader(); writer.writerows(rows)
            with self.assertRaises(ValueError):
                read_predictions(data, path)

    def test_probability_errors_and_undefined_auc_are_explicit(self):
        data = dataset_fixture()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_evaluation(data, np.ones((len(data), 3)), directory)
            only = data.subset([0, 3])
            result = save_evaluation(only, np.tile([1.0, 0.0, 0.0], (2, 1)), directory, bootstrap_replicates=10)
            self.assertIsNone(result["macro_auroc"])
            self.assertIsNone(result["confidence_intervals"]["macro_auroc"]["ci_low"])

    def test_bootstrap_repeats_identical_participant_draws(self):
        data = dataset_fixture()
        probabilities = np.eye(3)[[0, 0, 2, 1, 1, 2]]
        first = bootstrap_intervals(data.labels, probabilities, data.groups, replicates=30)
        second = bootstrap_intervals(data.labels, probabilities, data.groups, replicates=30)
        self.assertEqual(first, second)
        self.assertEqual(first["accuracy"]["estimate"], 4 / 6)


if __name__ == "__main__":
    unittest.main()
