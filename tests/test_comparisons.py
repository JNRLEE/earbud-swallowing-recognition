import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from earbud_swallowing.comparisons import (
    ComparisonConfig, _fit_model, _matrix_for, _predict_model, model_spec, parameter_grid,
    predict_comparison, recording_balanced_factor, refit_comparison, run_comparisons,
)
from earbud_swallowing.data import RecordingDataset
from earbud_swallowing.representations import FeatureMatrix, HANDCRAFTED_NAMES


def synthetic_comparison_data():
    generator = np.random.default_rng(72)
    rows, values = [], []
    for fold in range(1, 6):
        for label_index, label in enumerate(("L", "LD", "NoM")):
            for repeat in range(2):
                index = len(rows)
                rows.append(dict(recording_id=f"record_{index}", participant_id=f"participant_{index}",
                                 audio_path=f"audio_{index}.wav", label=label, outer_fold=fold))
                values.append(np.full(10, label_index * 5.0) + generator.normal(0, 0.1, 10))
    dataset = RecordingDataset(rows, [np.ones(32, dtype=np.float32)] * len(rows))
    matrix = FeatureMatrix(np.asarray(values), np.arange(len(rows)), HANDCRAFTED_NAMES,
                           "handcrafted", "recording", {"input": "synthetic feature vectors"},
                           tuple(row["recording_id"] for row in rows))
    return dataset, matrix


class ComparisonTests(unittest.TestCase):
    def test_source_protocol_seeds_trees_and_grid_order(self):
        original = model_spec("handcrafted_rf")
        generic = model_spec("mfcc_window_rf")
        self.assertEqual((original.seed, original.trees), (42, 200))
        self.assertEqual((generic.seed, generic.trees), (2042, 200))
        self.assertEqual(model_spec("duration_only").trees, 500)
        self.assertEqual(len(parameter_grid(original)), 8)
        self.assertEqual(parameter_grid(original)[1],
                         {"class_weight": None, "max_depth": None, "min_samples_leaf": 3})
        self.assertEqual(parameter_grid(generic)[1],
                         {"max_depth": None, "min_samples_leaf": 1, "class_weight": "balanced_subsample"})
        self.assertEqual(len(parameter_grid(model_spec("panns_window_lr"))), 8)

    def test_recording_balancing_does_not_count_longer_recordings_more(self):
        labels = np.array([0, 0, 0, 1, 2, 2])
        weights = np.array([1 / 3, 1 / 3, 1 / 3, 1, 0.5, 0.5])
        np.testing.assert_allclose(recording_balanced_factor(labels, weights), 1.0)

    def test_embedding_scaler_is_fit_only_to_training_units(self):
        values = np.array([[0.0], [1.0], [2.0], [1000.0]])
        matrix = FeatureMatrix(values, np.arange(4), ("feature",), "panns_window", "window")
        spec = model_spec("panns_window_lr")
        fitted = _fit_model(spec, {"C": 1.0, "class_weight": None}, matrix,
                            np.array([0, 1, 2, 0]), np.array([0, 1, 2]), 1)
        self.assertAlmostEqual(fitted["scaler"].mean_[0], 1.0)
        self.assertEqual(_predict_model(fitted, matrix, np.array([3])).shape, (1, 3))

    def test_nested_models_and_fixed_refit_round_trip(self):
        dataset, matrix = synthetic_comparison_data()
        settings = ComparisonConfig(model_names=("handcrafted_rf",), inner_folds=2,
                                    quick=True, bootstrap_replicates=0)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            report = run_comparisons(dataset, output / "clean", settings, feature_matrices={"handcrafted": matrix})
            directory = output / "clean" / "handcrafted_rf"
            prediction = predict_comparison(dataset, directory, feature_matrices={"handcrafted": matrix})
            self.assertEqual(prediction.shape, (30, 3))
            self.assertGreater(report["models"]["handcrafted_rf"]["classification"]["accuracy"], 0.95)
            for fold in range(1, 6):
                artifact = joblib.load(directory / f"fold_{fold}.joblib")
                held_out = set(dataset.groups[dataset.folds == fold])
                self.assertFalse(held_out & set(artifact["training_participant_ids"]))
            refit_comparison(dataset, directory, output / "refit", feature_matrices={"handcrafted": matrix},
                             bootstrap_replicates=0)
            repeated = predict_comparison(dataset, output / "refit", feature_matrices={"handcrafted": matrix})
            np.testing.assert_array_equal(prediction, repeated)
            metadata = json.loads((output / "refit" / "model.json").read_text())
            self.assertFalse(metadata["selection_repeated"])
            changed_rows = [dict(row) for row in dataset.rows]
            changed_rows[0]["outer_fold"] = 2
            changed = RecordingDataset(changed_rows, dataset.waveforms)
            with self.assertRaisesRegex(ValueError, "overlap"):
                predict_comparison(changed, directory, feature_matrices={"handcrafted": matrix})
            with self.assertRaisesRegex(ValueError, "preserve"):
                refit_comparison(changed, directory, output / "invalid_refit",
                                  feature_matrices={"handcrafted": matrix}, bootstrap_replicates=0)

    def test_imported_feature_names_cannot_mislabel_a_representation(self):
        dataset, matrix = synthetic_comparison_data()
        with self.assertRaisesRegex(ValueError, "representation"):
            _matrix_for(dataset, "mfcc_window", {"mfcc_window": matrix})


if __name__ == "__main__":
    unittest.main()
