"""End-to-end command checks using generated noise and temporary local outputs."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from earbud_swallowing.cli import main
from earbud_swallowing.data import load_dataset
from earbud_swallowing.reporting import PREDICTION_COLUMNS, read_predictions


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def command(self, arguments, expected=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main([str(value) for value in arguments])
        self.assertEqual(code, expected, stderr.getvalue())
        return (json.loads(stdout.getvalue()) if expected == 0 else stderr.getvalue())

    def example(self):
        report = self.command([
            "make-example", "--output", self.root / "example",
            "--participants-per-fold", 1, "--seconds", 0.08,
        ])
        self.assertFalse(report["clinical_results_reproduced"])
        self.assertIn("not clinical", report["input"])
        manifest = Path(report["manifest"])
        validation = self.command(["validate-manifest", manifest, "--check-files"])
        self.assertEqual(validation["recordings"], 15)
        self.assertEqual(validation["participants"], 5)
        self.assertEqual(validation["outer_folds"], [1, 2, 3, 4, 5])
        self.assertTrue(validation["files_checked"])
        return manifest, load_dataset(manifest)

    def assert_prediction_rows(self, dataset, directory):
        with (directory / "predictions.csv").open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(tuple(reader.fieldnames), PREDICTION_COLUMNS)
            rows = list(reader)
        self.assertEqual([row["recording_id"] for row in rows], dataset.recording_ids.tolist())
        self.assertEqual([row["participant_id"] for row in rows], dataset.groups.tolist())
        self.assertNotIn("audio_path", reader.fieldnames)
        return read_predictions(dataset, directory / "predictions.csv")

    def test_feature_comparison_and_evaluation_commands(self):
        manifest, dataset = self.example()
        archive = self.root / "mfcc_windows.npz"
        extracted = self.command([
            "extract-features", manifest, "--representation", "mfcc_window", "--output", archive,
        ])
        self.assertEqual(extracted["representation"], "mfcc_window")
        self.assertEqual(extracted["shape"][1], 80)
        self.assertGreater(extracted["shape"][0], len(dataset))
        with np.load(archive, allow_pickle=False) as saved:
            self.assertEqual(saved["recording_ids"].tolist(), dataset.recording_ids.tolist())
            self.assertEqual(len(saved["feature_names"]), 80)

        from earbud_swallowing.comparisons import extract_feature_matrix
        def extract_other_representations(data, representation, **kwargs):
            if representation == "mfcc_window":
                raise AssertionError("The supplied feature archive was not used")
            return extract_feature_matrix(data, representation, **kwargs)

        comparison_directory = self.root / "comparisons"
        with patch("earbud_swallowing.comparisons.extract_feature_matrix", side_effect=extract_other_representations):
            compared = self.command([
                "compare", manifest, "--output", comparison_directory,
                "--models", "handcrafted_rf", "duration_only", "mfcc_window_rf",
                "--feature-matrix", f"mfcc_window={archive}",
                "--quick", "--inner-folds", 2, "--bootstrap-replicates", 0,
            ])
        self.assertEqual(set(compared["models"]), {"handcrafted_rf", "duration_only", "mfcc_window_rf"})
        for name, trees in (("handcrafted_rf", 80), ("duration_only", 100), ("mfcc_window_rf", 80)):
            directory = comparison_directory / name
            report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["recordings"], 15)
            self.assertFalse(report["run"]["study_settings"])
            self.assertEqual(report["run"]["model"]["trees"], trees)
            probabilities = self.assert_prediction_rows(dataset, directory)
            np.testing.assert_allclose(probabilities.sum(1), 1)
            for fold in range(1, 6):
                artifact = joblib.load(directory / f"fold_{fold}.joblib")
                held_out = set(dataset.groups[dataset.folds == fold])
                self.assertFalse(held_out & set(artifact["training_participant_ids"]))
                self.assertEqual(artifact["outer_fold"], fold)

        original_directory = comparison_directory / "handcrafted_rf"
        evaluated_directory = self.root / "evaluated"
        evaluated = self.command([
            "evaluate", manifest, "--predictions", original_directory / "predictions.csv",
            "--output", evaluated_directory, "--bootstrap-replicates", 4,
        ])
        self.assertEqual(evaluated["recordings"], 15)
        before = json.loads((original_directory / "metrics.json").read_text())
        after = json.loads((evaluated_directory / "metrics.json").read_text())
        self.assertEqual(before["classification"], after["classification"])
        self.assertEqual(before["confusion_matrix"], after["confusion_matrix"])
        self.assertEqual(after["confidence_intervals"]["macro_f1"]["replicates"], 4)
        np.testing.assert_array_equal(self.assert_prediction_rows(dataset, original_directory),
                                      self.assert_prediction_rows(dataset, evaluated_directory))

        invalid_archive = self.root / "different_recordings.npz"
        with np.load(archive, allow_pickle=False) as saved:
            values = {key: saved[key].copy() for key in saved.files}
        ids = values["recording_ids"].tolist()
        ids[0] = "unrelated-recording"
        values["recording_ids"] = np.asarray(ids)
        np.savez_compressed(invalid_archive, **values)
        error = self.command([
            "compare", manifest, "--models", "mfcc_window_rf", "--quick", "--inner-folds", 2,
            "--feature-matrix", f"mfcc_window={invalid_archive}",
            "--output", self.root / "rejected", "--bootstrap-replicates", 0,
        ], expected=2)
        self.assertIn("same unique recording identifiers", error)
        self.assertFalse(list((self.root / "rejected").glob("**/*.joblib")))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency is unavailable")
    def test_cnn_training_prediction_and_clean_robustness_commands(self):
        import torch
        from earbud_swallowing.training import SpectrogramStore, _row_identities, load_checkpoint

        torch.set_num_threads(1)
        manifest, dataset = self.example()
        model_directory = self.root / "cnn"
        trained = self.command([
            "train-cnn", manifest, "--output", model_directory, "--device", "cpu",
            "--max-epochs", 1, "--inner-folds", 2, "--seeds", 0,
            "--threads", 1, "--bootstrap-replicates", 0, "--no-mixed-precision",
        ])
        self.assertEqual(trained["recordings"], len(dataset))
        metadata = json.loads((model_directory / "training_summary.json").read_text())
        self.assertEqual(metadata["config"]["folds"], [1, 2, 3, 4, 5])
        self.assertEqual(metadata["config"]["seeds"], [0])
        self.assertEqual(len(metadata["runs"]), 5)
        report = json.loads((model_directory / "metrics.json").read_text())
        self.assertFalse(report["run"]["settings_match_protocol"])
        self.assertFalse(report["run"]["clinical_results_reproduced"])
        self.assertTrue((model_directory / "run.log").is_file())
        self.assertIn("Epoch 1/1", (model_directory / "run.log").read_text())
        store = SpectrogramStore(dataset.waveforms)
        identities = np.asarray(_row_identities(dataset))
        for run in metadata["runs"]:
            fold = run["fold"]
            self.assertEqual(run["inner_best_epochs"], [1, 1])
            self.assertEqual(run["final_epochs"], 1)
            self.assertEqual((run["n_train"], run["n_test"]), (12, 3))
            checkpoint = load_checkpoint(model_directory / run["checkpoint"])
            expected_mean, expected_sd = store.norm_stats(np.flatnonzero(dataset.folds != fold))
            torch.testing.assert_close(checkpoint.mean, expected_mean, rtol=0, atol=0)
            torch.testing.assert_close(checkpoint.sd, expected_sd, rtol=0, atol=0)
            self.assertEqual(checkpoint.metadata["held_out_rows_sha256"], identities[dataset.folds == fold].tolist())
        predicted_directory = self.root / "cnn_predictions"
        self.command([
            "predict-cnn", manifest, "--model-directory", model_directory,
            "--output", predicted_directory, "--device", "cpu", "--threads", 1,
            "--bootstrap-replicates", 0,
        ])
        predicted_report = json.loads((predicted_directory / "metrics.json").read_text())
        self.assertEqual(predicted_report["classification"], report["classification"])
        np.testing.assert_array_equal(self.assert_prediction_rows(dataset, model_directory),
                                      self.assert_prediction_rows(dataset, predicted_directory))

        robustness_directory = self.root / "robustness"
        robust = self.command([
            "robustness", manifest, "--model", "cnn", "--model-directory", model_directory,
            "--conditions", "white_10dB", "rate_8000", "symmetric_2s",
            "--no-matched", "--no-lowband-noise", "--bootstrap-replicates", 3,
            "--output", robustness_directory,
        ])
        self.assertEqual(robust["runs"], 4)
        self.assertFalse(robust["clinical_results_reproduced"])
        summary = json.loads((robustness_directory / "robustness_summary.json").read_text())
        self.assertEqual(summary["plan"], {"clean": ["clean", "white_10dB", "rate_8000", "symmetric_2s"]})
        self.assertFalse((robustness_directory / "fitted").exists())
        for result in summary["results"]:
            self.assertEqual(result["training_condition"], "clean")
            self.assertEqual(result["inference"], "held-out outer folds")
            self.assertEqual(result["macro_f1_change"]["direction"], "condition_minus_clean_baseline")
            self.assert_prediction_rows(dataset, robustness_directory / result["report_directory"])

        error = self.command([
            "robustness", manifest, "--cnn-directory", model_directory,
            "--reference-directory", self.root / "reference", "--model-directory", model_directory,
            "--output", self.root / "invalid_robustness", "--bootstrap-replicates", 3,
        ], expected=2)
        self.assertIn("both model directories and no single-model directory", error)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
            main(["robustness", str(manifest), "--output", str(self.root / "invalid_bootstrap"),
                  "--model-directory", str(model_directory), "--bootstrap-replicates", "0"])
        self.assertEqual(stopped.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
