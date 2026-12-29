"""Perturbation ordering, reproducibility and full runner checks on generated audio."""

import json
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly

from earbud_swallowing.audio import rest_window
from earbud_swallowing.data import RecordingDataset
from earbud_swallowing.robustness import (
    add_noise, check_clean_reproduction, experiment_plan, paired_change_comparison, quietest_segment,
    resample_audio, run_robustness, run_robustness_comparison, study_conditions, transform_dataset, trim,
)


def synthetic_dataset():
    rows, raw, prepared = [], [], []
    rng = np.random.default_rng(271)
    for fold in (1, 2):
        for index, label in enumerate(("L", "LD", "NoM")):
            waveform = rng.normal(0, 0.03, 32000 + index * 1200).astype(np.float32)
            rows.append({"recording_id": f"recording-{fold}-{index}",
                         "participant_id": f"participant-{fold}-{index}",
                         "audio_path": f"audio-{fold}-{index}.wav", "label": label,
                         "outer_fold": fold, "randomization_index": fold * 10 + index})
            raw.append(waveform)
            prepared.append(rest_window(waveform) if label == "NoM" else waveform)
    return RecordingDataset(rows, prepared, raw)


class PerturbationTests(unittest.TestCase):
    def test_white_noise_seed_and_snr_match_direct_reference(self):
        signal = np.linspace(-0.4, 0.4, 4000, dtype=np.float32)
        output, achieved, clip_fraction = add_noise(signal, 23, "white", 10)
        rng = np.random.default_rng(np.random.SeedSequence([42, 23, 1, 10]))
        noise = rng.standard_normal(len(signal))
        noise -= noise.mean()
        noise /= np.sqrt(np.mean(noise ** 2))
        noise *= np.sqrt(np.mean(signal.astype(float) ** 2)) / np.sqrt(10)
        np.testing.assert_array_equal(output, (signal.astype(float) + noise).astype(np.float32))
        self.assertAlmostEqual(achieved, 10)
        self.assertEqual(clip_fraction, 0)
        np.testing.assert_array_equal(output, add_noise(signal, 23, "white", 10)[0])
        self.assertFalse(np.array_equal(output, add_noise(signal, 24, "white", 10)[0]))

    def test_pink_noise_power_slope_and_no_clipping(self):
        signal = np.full(32768, 0.9, dtype=np.float32)
        noisy, achieved, clipped = add_noise(signal, 17, "pink", 0)
        power = np.abs(np.fft.rfft(noisy.astype(float) - signal)) ** 2
        # Pink power falls with frequency rather than being a low-pass cutoff.
        self.assertGreater(power[10:200].mean(), 8 * power[2000:4000].mean())
        self.assertAlmostEqual(achieved, 0, places=12)
        self.assertGreater(clipped, 0)
        self.assertGreater(np.abs(noisy).max(), 1)
        silent, achieved, clipped = add_noise(np.zeros(100), 17, "white", 0)
        self.assertTrue(np.isnan(achieved))
        self.assertEqual(clipped, 0)
        self.assertFalse(silent.any())

    def test_resampling_filter_and_nom_order(self):
        dataset = synthetic_dataset()
        transformed = transform_dataset(dataset, "rate_8000", model="handcrafted_rf")
        self.assertEqual(transformed.sample_rate, 8000)
        for index, row in enumerate(dataset.rows):
            reference = resample_poly(dataset.raw_waveforms[index].astype(float), 1, 4,
                                      window=("kaiser", 5.0)).astype(np.float32)
            if row["label"] == "NoM":
                reference = rest_window(reference, 8000)
            np.testing.assert_array_equal(transformed.waveforms[index], reference)
        cnn = transform_dataset(dataset, "rate_8000", model="cnn")
        self.assertEqual(cnn.sample_rate, 32000)
        for band, actual in zip(transformed.waveforms, cnn.waveforms):
            np.testing.assert_array_equal(actual, resample_audio(band, 8000, 32000))

    def test_combined_noise_precedes_band_limiting(self):
        dataset = synthetic_dataset()
        transformed = transform_dataset(dataset, "rate_8000+pink_10dB")
        for index, actual in enumerate(transformed.waveforms):
            noisy = add_noise(dataset.waveforms[index], dataset.randomization_indices[index], "pink", 10)[0]
            reference = resample_audio(resample_audio(noisy, 32000, 8000), 8000, 32000)
            np.testing.assert_array_equal(actual, reference)

    def test_boundary_minimum_room_tone_and_nom_unchanged(self):
        audio = np.ones(64000, dtype=np.float32)
        audio[16000:32000] = 0
        tone, start, rms = quietest_segment(audio)
        self.assertEqual(start, 16000)
        self.assertEqual(rms, 0)
        self.assertFalse(tone.any())
        segment, left, right, limited = trim(audio, 32000, 2, 2)
        self.assertEqual(len(segment), 32000)
        self.assertEqual((left, right, limited), (0.5, 0.5, 1))
        dataset = synthetic_dataset()
        for name in ("symmetric_2s", "asymmetric_2s", "extension_2s"):
            transformed = transform_dataset(dataset, name)
            for index, row in enumerate(dataset.rows):
                if row["label"] == "NoM":
                    np.testing.assert_array_equal(transformed.waveforms[index], dataset.waveforms[index])

    def test_randomization_indices_survive_subsetting(self):
        dataset = synthetic_dataset()
        subset = dataset.subset([3, 1])
        for name in ("white_10dB", "asymmetric_2s"):
            full = transform_dataset(dataset, name)
            transformed = transform_dataset(subset, name)
            for actual, expected in zip(transformed.waveforms, (full.waveforms[3], full.waveforms[1])):
                np.testing.assert_array_equal(actual, expected)

    def test_plan_preserves_matched_training_and_lowband_scope(self):
        plan = experiment_plan(lowband_noise=True)
        self.assertEqual(len(plan["white_10dB"]), 6)
        self.assertTrue(all(name == "clean" or name.startswith("white_") for name in plan["white_10dB"]))
        self.assertEqual(len(plan["rate_8000"]), 11)
        self.assertEqual(len(plan["rate_16000"]), 3)
        self.assertEqual(len([c for c in study_conditions().values() if c.family == "boundaries"]), 10)
        clean_only = experiment_plan(matched=False)
        self.assertEqual(list(clean_only), ["clean"])


class RunnerTests(unittest.TestCase):
    def test_paired_runner_forwards_separate_original_prediction_references(self):
        dataset = synthetic_dataset()
        perfect = np.eye(3)[np.tile(np.arange(3), 2)]
        wrong = np.roll(perfect, 1, axis=1)
        cnn = {"probabilities": {"clean__clean": perfect, "clean__white_10dB": perfect}}
        rf = {"probabilities": {"clean__clean": perfect, "clean__white_10dB": wrong}}
        with tempfile.TemporaryDirectory() as directory, patch(
                "earbud_swallowing.robustness.run_robustness", side_effect=[cnn, rf]) as run:
            result = run_robustness_comparison(dataset, directory, cnn_directory="local-cnn",
                                                reference_directory="local-rf", bootstrap_replicates=3,
                                                cnn_reference_probabilities=perfect,
                                                rf_reference_probabilities=wrong)
            self.assertIs(run.call_args_list[0].kwargs["reference_probabilities"], perfect)
            self.assertIs(run.call_args_list[1].kwargs["reference_probabilities"], wrong)
            contrast = next(row for row in result["contrasts"] if row["condition"] == "clean__white_10dB")
            self.assertAlmostEqual(contrast["estimate"], 1)
            self.assertTrue((Path(directory) / "paired_model_changes.json").exists())

    def test_original_clean_prediction_gate(self):
        labels = ["L", "LD", "NoM"] * 2
        reference = np.eye(3)[np.tile(np.arange(3), 2)]
        self.assertTrue(check_clean_reproduction(labels, reference, reference)["accepted"])
        self.assertFalse(check_clean_reproduction(labels, reference, np.roll(reference, 1, axis=1))["accepted"])

    def test_reference_rf_predictions_and_matched_refits_end_to_end(self):
        from earbud_swallowing.comparisons import ComparisonConfig, run_comparisons
        base = synthetic_dataset()
        rows, prepared, raw = [], [], []
        for fold in (1, 2):
            for person in range(4):
                for label_index, label in enumerate(("L", "LD", "NoM")):
                    index = (fold - 1) * 3 + label_index
                    rows.append({"recording_id": f"recording-{fold}-{person}-{label_index}",
                                 "participant_id": f"participant-{fold}-{person}",
                                 "audio_path": f"audio-{fold}-{person}-{label_index}.wav",
                                 "label": label, "outer_fold": fold})
                    prepared.append(base.waveforms[index])
                    raw.append(base.raw_waveforms[index])
        dataset = RecordingDataset(rows, prepared, raw)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_comparisons(dataset, root / "trained", ComparisonConfig(
                model_names=("handcrafted_rf",), inner_folds=2, quick=True, bootstrap_replicates=3))
            result = run_robustness(dataset, root / "perturbed", model="handcrafted_rf",
                                    model_directory=root / "trained" / "handcrafted_rf",
                                    conditions=["rate_8000", "white_10dB", "symmetric_2s"],
                                    bootstrap_replicates=3)
            self.assertEqual(result["plan"]["rate_8000"], ["rate_8000"])
            self.assertEqual(len(result["probabilities"]), 7)
            refit = json.loads((root / "perturbed" / "fitted" / "rate_8000" / "model.json").read_text())
            self.assertFalse(refit["selection_repeated"])
            self.assertEqual(refit["sample_rate_hz"], 8000)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional CNN dependency is unavailable")
    def test_cnn_saved_fold_models_and_fixed_epoch_noise_refits(self):
        from earbud_swallowing.training import TrainingConfig, run_training
        dataset = synthetic_dataset()
        config = TrainingConfig(seeds=(0,), folds=(1, 2), max_epochs=1, inner_splits=2,
                                batch_size=3, device="cpu", mixed_precision=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_training(dataset, root / "trained", config, fixed_epochs={(0, 1): 1, (0, 2): 1})
            result = run_robustness(dataset, root / "perturbed", model_directory=root / "trained",
                                    conditions=["white_10dB"], bootstrap_replicates=3)
            summary = json.loads((root / "perturbed" / "fitted" / "white_10dB" / "training_summary.json").read_text())
            self.assertTrue(all(run["final_epochs"] == 1 and run["inner_best_epochs"] == []
                                for run in summary["runs"]))
            self.assertEqual(result["plan"]["white_10dB"], ["clean", "white_10dB"])
            self.assertEqual(len(result["probabilities"]), 4)

    def test_matched_runner_calls_train_and_test_conditions_and_saves_local_reports(self):
        dataset = synthetic_dataset()

        class Backend:
            def __init__(self):
                self.fits = []
                self.predictions = []

            def baseline(self):
                return "clean"

            def fit(self, transformed, output, condition):
                self.fits.append((condition, transformed))
                return condition

            def predict(self, transformed, fitted):
                self.predictions.append((fitted, transformed))
                return np.tile([0.7, 0.2, 0.1], (len(transformed), 1))

        backend = Backend()
        with tempfile.TemporaryDirectory() as directory:
            result = run_robustness(dataset, directory, backend=backend,
                                    conditions=["white_10dB", "rate_8000", "symmetric_2s"],
                                    bootstrap_replicates=4)
            report = json.loads((Path(directory) / "robustness_summary.json").read_text())
            self.assertTrue((Path(directory) / "clean__white_10dB" / "predictions.csv").exists())
        self.assertEqual({name for name, _ in backend.fits}, {"white_10dB", "rate_8000"})
        self.assertEqual(len(backend.predictions), 7)
        self.assertEqual(report["results"][1]["training_condition"], "clean")
        self.assertEqual(report["results"][1]["test_condition"], "white_10dB")
        self.assertFalse(result["clinical_results_reproduced"])
        for fitted, transformed in backend.fits:
            expected = transform_dataset(dataset, fitted)
            for actual, wanted in zip(transformed.waveforms, expected.waveforms):
                np.testing.assert_array_equal(actual, wanted)

    def test_paired_changes_keep_all_four_arms_aligned(self):
        labels = np.asarray(["L", "LD", "NoM"] * 3)
        groups = ["subject-a"] * 3 + ["subject-b"] * 3 + ["subject-c"] * 3
        perfect = np.eye(3)[np.tile(np.arange(3), 3)]
        wrong = np.roll(perfect, 1, axis=1)
        comparison = paired_change_comparison(labels, groups, perfect, perfect, perfect, wrong,
                                               bootstrap_replicates=6)
        self.assertAlmostEqual(comparison["estimate"], 1)
        self.assertEqual(comparison["interpretation"], "cnn_more_robust")
        zero = paired_change_comparison(labels, groups, perfect, wrong, perfect, wrong,
                                        bootstrap_replicates=6)
        self.assertEqual((zero["estimate"], zero["ci_low"], zero["ci_high"]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
