"""Small generated-data checks for nested training and reusable model artifacts."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
    from earbud_swallowing import training
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is optional")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = np.random.default_rng(81)
        # Each participant contributes every instructed class, in one outer fold.
        rows, waves, labels, groups, folds = [], [], [], [], []
        for fold in range(1, 6):
            for label in ("L", "LD", "NoM"):
                index = len(rows)
                rows.append({"recording_id": f"synthetic-{index}"})
                waves.append(rng.normal(0, 0.1, 640 + 11 * index).astype(np.float32))
                labels.append(label)
                groups.append(f"participant-{fold}")
                folds.append(fold)
        cls.dataset = SimpleNamespace(rows=rows, waveforms=waves, labels=np.array(labels),
                                      groups=np.array(groups), folds=np.array(folds))

    def test_default_protocol_and_invalid_settings(self):
        config = training.TrainingConfig()
        self.assertEqual(config.seeds, (0, 1, 2))
        self.assertEqual(config.folds, (1, 2, 3, 4, 5))
        self.assertEqual((config.max_epochs, config.inner_splits, config.batch_size), (60, 4, 32))
        self.assertEqual((config.learning_rate, config.weight_decay), (0.001, 0.0001))
        for kwargs in ({"seeds": ()}, {"folds": (0,)}, {"folds": (1, 1)},
                       {"max_epochs": 0}, {"inner_splits": 1}, {"learning_rate": float("nan")},
                       {"frequency_mask_max": 65}, {"inference_batch_size": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                training.TrainingConfig(**kwargs)

    def test_inner_splits_exclude_outer_participants(self):
        data = self.dataset
        labels = np.array([("L", "LD", "NoM").index(label) for label in data.labels])
        for fold in range(1, 6):
            partitions = training.inner_partitions(labels, data.groups, data.folds, fold)
            self.assertEqual(len(partitions), 4)
            validation_rows = []
            for train, validation in partitions:
                self.assertFalse(set(data.groups[train]) & set(data.groups[validation]))
                self.assertNotIn(fold, data.folds[train])
                self.assertNotIn(fold, data.folds[validation])
                validation_rows.extend(validation)
            self.assertEqual(sorted(validation_rows), np.flatnonzero(data.folds != fold).tolist())

    def test_epoch_ties_choose_earliest_and_median_rounds_up(self):
        curves = [[{"validation_macro_f1": score} for score in scores]
                  for scores in ([0.7, 0.7, 0.6], [0.1, 0.8, 0.8],
                                 [0.1, 0.2, 0.8], [0.1, 0.2, 0.3, 0.8])]
        self.assertEqual(training.select_epochs(curves), ([1, 2, 3, 4], 3))

    def test_normalization_uses_original_training_frames_only(self):
        waves = [np.zeros(3200, dtype=np.float32),
                 np.random.default_rng(5).normal(0, 0.3, 3500).astype(np.float32)]
        store = training.SpectrogramStore(waves)
        mean, sd = store.norm_stats([0])
        expected = training.logmel(waves[0])
        np.testing.assert_array_equal(mean.numpy().ravel(), expected.mean(1, dtype=np.float64).astype(np.float32))
        self.assertEqual(int(store.lengths[0]), 11)
        self.assertEqual(store.crop(0, 0).shape, (64, 400))
        self.assertTrue(torch.all(sd > 0))

    def test_sliding_predictions_are_mean_probabilities(self):
        store = training.SpectrogramStore([
            np.random.default_rng(8).normal(0, 0.1, 5 * 32000).astype(np.float32)])
        mean, sd = store.norm_stats([0])
        model = training.SwallowCNN().eval()
        config = training.TrainingConfig(inference_batch_size=1, mixed_precision=False)
        actual = training.predict_proba(model, store, [0], mean, sd, config)
        windows = store.windows(0)
        self.assertEqual(windows, [0, 100, 101])
        x, lengths = training.make_batch(store, [0] * len(windows), mean, sd, starts=windows)
        with torch.no_grad():
            expected = torch.softmax(model(x, lengths).float(), dim=1).numpy().mean(0)
        np.testing.assert_allclose(actual[0], expected, rtol=1e-6, atol=1e-7)

    def test_one_epoch_training_checkpoint_and_inference_roundtrip(self):
        store = training.SpectrogramStore(self.dataset.waveforms[:3])
        config = training.TrainingConfig(device="cpu", mixed_precision=False)
        result = training.fit_model(store, np.arange(3), np.arange(3), epochs=1, seed=7,
                                     config=config, test_indices=np.arange(3))
        self.assertTrue(np.isfinite(result["curve"][0]["train_loss"]))
        np.testing.assert_array_equal(result["class_weights"], np.ones(3, dtype=np.float32))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            training.save_checkpoint(path, result, {"seed": 0, "fold": 1, "mixed_precision": False})
            loaded = training.load_checkpoint(path)
            predicted = training.predict_recordings(loaded, self.dataset.waveforms[:3])
            np.testing.assert_array_equal(predicted, result["probabilities"])
            payload = torch.load(path, weights_only=True)
            payload["sd"][0] = 0
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "normalization"):
                training.load_checkpoint(path)

    def test_nested_runner_selects_refits_and_averages_seeds(self):
        calls = []
        def fake_fit(store, labels, indices, **kwargs):
            calls.append((np.array(indices), kwargs.copy()))
            mean, sd = store.norm_stats(indices)
            result = {"model": training.SwallowCNN(), "mean": mean, "sd": sd,
                      "class_weights": np.ones(3),
                      "curve": [{"epoch": 1, "train_loss": 1.0, "validation_macro_f1": 0.2},
                                {"epoch": 2, "train_loss": 0.5, "validation_macro_f1": 0.4}]}
            if "test_indices" in kwargs:
                probability = np.array([0.2, 0.3, 0.5]) if kwargs["seed"] < 100000 else np.array([0.4, 0.4, 0.2])
                result["probabilities"] = np.tile(probability, (len(kwargs["test_indices"]), 1))
            return result
        config = training.TrainingConfig(seeds=(0, 1), folds=(1,), max_epochs=2, device="cpu")
        with tempfile.TemporaryDirectory() as directory, patch.object(training, "fit_model", side_effect=fake_fit):
            result = training.run_training(self.dataset, directory, config)
            self.assertEqual(len(calls), 10)
            self.assertEqual([call[1]["seed"] for call in calls],
                             [100, 101, 102, 103, 199, 100100, 100101, 100102, 100103, 100199])
            self.assertEqual([call[1]["epochs"] for call in calls], [2] * 10)
            for indices, kwargs in calls:
                self.assertNotIn(1, self.dataset.folds[indices])
                if "test_indices" in kwargs:
                    np.testing.assert_array_equal(kwargs["test_indices"], [0, 1, 2])
            np.testing.assert_allclose(result["probabilities"], np.tile([0.3, 0.35, 0.35], (3, 1)))
            resumed = training.run_training(self.dataset, directory, config)
            self.assertEqual(len(calls), 10)
            np.testing.assert_array_equal(resumed["probabilities"], result["probabilities"])
            changed = training.TrainingConfig(seeds=(0, 1), folds=(1,), max_epochs=3, device="cpu")
            with self.assertRaisesRegex(ValueError, "different data or settings"):
                training.run_training(self.dataset, directory, changed)
            metadata = json.loads((Path(directory) / "training_settings.json").read_text())
            self.assertEqual(metadata["config"]["max_epochs"], 2)
            with np.load(Path(directory) / "fixed_window_seed0_fold1_probabilities.npz") as saved:
                probabilities = saved["probabilities"].copy()
                indices = saved["indices"].copy()
            np.savez_compressed(Path(directory) / "fixed_window_seed0_fold1_probabilities.npz",
                                indices=indices, probabilities=probabilities[:, ::-1])
            with self.assertRaisesRegex(ValueError, "artifacts have changed"):
                training.run_training(self.dataset, directory, config)

    def test_fixed_epochs_skip_inner_selection_and_predict_directory(self):
        config = training.TrainingConfig(seeds=(0,), folds=(1,), max_epochs=1,
                                         device="cpu", mixed_precision=False)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(training, "inner_partitions", side_effect=AssertionError("unexpected selection")):
                result = training.run_training(self.dataset, directory, config, fixed_epochs={(0, 1): 1})
            self.assertEqual(result["runs"][0]["epoch_selection"], "fixed-from-clean")
            predicted = training.predict_oof(self.dataset, directory)
            np.testing.assert_array_equal(predicted["selected_indices"], [0, 1, 2])
            np.testing.assert_array_equal(predicted["probabilities"], result["probabilities"])
            data = self.dataset
            subset = SimpleNamespace(rows=data.rows[:1], waveforms=data.waveforms[:1],
                                     labels=data.labels[:1], groups=data.groups[:1], folds=data.folds[:1])
            selected = training.predict_oof(subset, directory)
            np.testing.assert_array_equal(selected["probabilities"], result["probabilities"][:1])
            unrelated_rows = [dict(row, recording_id="other-" + row["recording_id"]) for row in data.rows]
            unrelated = SimpleNamespace(**{**vars(data), "rows": unrelated_rows})
            with self.assertRaisesRegex(ValueError, "held-out recordings"):
                training.predict_oof(unrelated, directory)
            summary = json.loads((Path(directory) / "training_summary.json").read_text())
            summary["runs"][0]["checkpoint"] = "../outside.pt"
            (Path(directory) / "training_summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "filenames"):
                training.predict_oof(self.dataset, directory)

    def test_outer_participant_leakage_is_rejected(self):
        data = self.dataset
        groups = data.groups.copy()
        groups[3] = groups[0]
        invalid = SimpleNamespace(**{**vars(data), "groups": groups})
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "multiple outer"):
            training.run_training(invalid, directory, training.TrainingConfig(max_epochs=1))


if __name__ == "__main__":
    unittest.main()
