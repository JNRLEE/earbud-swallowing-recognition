"""Deterministic audio perturbations and held-out-fold robustness experiments."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import logging
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.signal import resample_poly

from .audio import SAMPLE_RATE, rest_window, validate_audio
from .features import CLASS_ORDER
from .metrics import classification_metrics, paired_subject_bootstrap, cluster_resample_indices

NOISE_SEED = 42
BOOTSTRAP_SEED = 2042
SNR_LEVELS = (30, 20, 10, 5, 0)
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioCondition:
    """One study perturbation; boundary indices preserve the random stream."""

    name: str
    family: str
    rate: int | None = None
    noise_type: str | None = None
    snr_db: int | None = None
    magnitude_seconds: float = 0.0
    boundary_index: int = 0


def study_conditions(*, lowband_noise: bool = False) -> dict[str, AudioCondition]:
    conditions = {"clean": AudioCondition("clean", "clean")}
    for rate in (16000, 8000):
        name = f"rate_{rate}"
        conditions[name] = AudioCondition(name, "sampling_rate", rate=rate)
    for noise_type in ("white", "pink"):
        for snr in SNR_LEVELS:
            name = f"{noise_type}_{snr}dB"
            conditions[name] = AudioCondition(name, "noise", noise_type=noise_type, snr_db=snr)
    index = 1
    for family, magnitudes in (("symmetric", (0.25, 0.5, 1.0, 2.0)),
                               ("asymmetric", (0.5, 1.0, 2.0)),
                               ("extension", (0.5, 1.0, 2.0))):
        for magnitude in magnitudes:
            name = f"{family}_{magnitude:g}s"
            conditions[name] = AudioCondition(name, "boundaries", magnitude_seconds=magnitude,
                                               boundary_index=index)
            index += 1
    if lowband_noise:
        for rate, noise_type, snr in ([(8000, nt, snr) for nt in ("white", "pink") for snr in SNR_LEVELS]
                                      + [(16000, nt, 10) for nt in ("white", "pink")]):
            name = f"rate_{rate}+{noise_type}_{snr}dB"
            conditions[name] = AudioCondition(name, "lowband_noise", rate=rate,
                                               noise_type=noise_type, snr_db=snr)
    return conditions


def unit_noise(n_samples: int, noise_type: str, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean white or pink noise with unit RMS, before signal scaling."""
    if n_samples < 2:
        raise ValueError("At least two samples are needed for zero-mean noise")
    white = rng.standard_normal(n_samples)
    if noise_type == "white":
        noise = white
    elif noise_type == "pink":
        spectrum = np.fft.rfft(white)
        frequencies = np.fft.rfftfreq(n_samples)
        scale = np.zeros_like(frequencies)
        scale[1:] = 1.0 / np.sqrt(frequencies[1:])
        noise = np.fft.irfft(spectrum * scale, n_samples)
    else:
        raise ValueError("Noise type must be white or pink")
    noise = noise - noise.mean()
    return noise / np.sqrt(np.mean(noise ** 2))


def add_noise(audio, randomization_index: int, noise_type: str, snr_db: int):
    """Add seeded noise after task preparation; retain float32 without clipping.

    The randomization index must retain its original value when rows are
    reordered or subset. Noise is fixed across training epochs.
    """
    values = validate_audio(audio).astype(np.float64)
    if noise_type not in ("white", "pink") or snr_db not in SNR_LEVELS:
        raise ValueError("Use a declared study noise type and SNR")
    if int(randomization_index) != randomization_index or randomization_index < 0:
        raise ValueError("Randomization index must be a nonnegative integer")
    noise_code = {"white": 1, "pink": 2}[noise_type]
    rng = np.random.default_rng(np.random.SeedSequence(
        [NOISE_SEED, int(randomization_index), noise_code, int(snr_db)]))
    signal_rms = float(np.sqrt(np.mean(values ** 2)))
    noise = unit_noise(len(values), noise_type, rng)
    noise *= signal_rms / (10.0 ** (snr_db / 20.0))
    noisy = (values + noise).astype(np.float32)
    achieved = (float(10.0 * np.log10(np.mean(values ** 2) / np.mean(noise ** 2)))
                if signal_rms > 0 else float("nan"))
    return noisy, achieved, float(np.mean(np.abs(noisy) > 1.0))


def resample_audio(audio, sample_rate: int, target_rate: int) -> np.ndarray:
    """Polyphase resampling with the study's default Kaiser anti-alias filter."""
    values = validate_audio(audio)
    if sample_rate <= 0 or target_rate <= 0:
        raise ValueError("Sampling rates must be positive")
    if sample_rate == target_rate:
        return values
    ratio = Fraction(target_rate, sample_rate)
    return resample_poly(values.astype(np.float64), ratio.numerator, ratio.denominator,
                         window=("kaiser", 5.0)).astype(np.float32)


def quietest_segment(audio, sample_rate: int = SAMPLE_RATE):
    """Own-recording 0.5-s minimum-RMS room tone, searched every 10 ms."""
    values = validate_audio(audio)
    size, hop = int(round(0.5 * sample_rate)), max(1, int(round(0.01 * sample_rate)))
    if size < 1:
        raise ValueError("Sampling rate must be positive")
    if len(values) <= size:
        return values.copy(), 0, float(np.sqrt(np.mean(values.astype(np.float64) ** 2)))
    cumulative = np.concatenate([[0.0], np.cumsum(values.astype(np.float64) ** 2)])
    starts = np.arange(0, len(values) - size + 1, hop)
    energy = (cumulative[starts + size] - cumulative[starts]) / size
    index = int(np.argmin(energy))
    start = int(starts[index])
    return values[start:start + size].copy(), start, float(np.sqrt(energy[index]))


def trim(audio, sample_rate: int, start_seconds: float, end_seconds: float):
    """Proportionally limit trims to retain at least the original clip or 1 s."""
    values = validate_audio(audio)
    if sample_rate <= 0 or min(start_seconds, end_seconds) < 0:
        raise ValueError("Sampling rate must be positive and trims nonnegative")
    limited = int(len(values) / sample_rate - start_seconds - end_seconds < 1.0)
    if limited:
        available = max(0.0, len(values) / sample_rate - 1.0)
        total = start_seconds + end_seconds
        scale = available / total if total > 0 else 0.0
        start_seconds, end_seconds = start_seconds * scale, end_seconds * scale
    first, last = int(round(start_seconds * sample_rate)), int(round(end_seconds * sample_rate))
    result = values[first:len(values) - last] if last > 0 else values[first:]
    return result, first / sample_rate, last / sample_rate, limited


def perturb_waveform(audio, condition: AudioCondition, *, randomization_index: int,
                     sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply a condition to already prepared audio (resampling handled separately)."""
    values = validate_audio(audio)
    if condition.family == "clean":
        return values
    if condition.family in ("noise", "lowband_noise"):
        return add_noise(values, randomization_index, condition.noise_type, condition.snr_db)[0]
    if condition.family != "boundaries":
        raise ValueError("Use transform_dataset for sampling-rate conditions")
    magnitude = condition.magnitude_seconds
    if condition.name.startswith("symmetric_"):
        return trim(values, sample_rate, magnitude, magnitude)[0]
    if condition.name.startswith("asymmetric_"):
        rng = np.random.default_rng([NOISE_SEED, int(randomization_index), condition.boundary_index])
        left, right = rng.uniform(0.0, magnitude, size=2)
        return trim(values, sample_rate, float(left), float(right))[0]
    if not condition.name.startswith("extension_"):
        raise ValueError("Unknown boundary condition")
    tone, _, _ = quietest_segment(values, sample_rate)
    count = int(round(magnitude * sample_rate))
    padding = np.tile(tone, int(np.ceil(count / len(tone))))[:count]
    return np.concatenate([padding, values, padding]).astype(np.float32)


def transform_dataset(dataset, condition: str | AudioCondition, *, model: str = "cnn"):
    """Preserve task windows, row random streams, and model-specific sample rates.

    For resampling alone, NoM is windowed *after* downsampling the original
    recording. Combined low-band noise instead adds noise to the prepared
    segment first. CNN audio is returned to 32 kHz; scalar RF features are
    evaluated at their actual reduced sampling rate.
    """
    if isinstance(condition, str):
        condition = study_conditions(lowband_noise=True)[condition]
    if dataset.sample_rate != SAMPLE_RATE:
        raise ValueError("Perturbations must start from the original 32-kHz dataset")
    target_rate = condition.rate if condition.rate is not None else SAMPLE_RATE
    output_rate = SAMPLE_RATE if model == "cnn" else target_rate
    transformed = []
    indices = dataset.randomization_indices
    if indices is None:
        raise ValueError("Dataset must retain stable recording randomization indices")
    for index, (row, prepared) in enumerate(zip(dataset.rows, dataset.waveforms)):
        no_movement = row["label"] == "NoM"
        if condition.family == "sampling_rate":
            if dataset.raw_waveforms is None and no_movement:
                raise ValueError("Original NoM waveforms are required before resampling")
            raw = dataset.raw_waveforms[index] if dataset.raw_waveforms is not None else prepared
            audio = resample_audio(raw, SAMPLE_RATE, target_rate)
            if no_movement:
                audio = rest_window(audio, target_rate)
        elif condition.family == "boundaries" and no_movement:
            audio = prepared
        else:
            audio = perturb_waveform(prepared, condition, randomization_index=int(indices[index]))
            if condition.family == "lowband_noise":
                audio = resample_audio(audio, SAMPLE_RATE, target_rate)
        if condition.rate is not None and model == "cnn":
            audio = resample_audio(audio, target_rate, SAMPLE_RATE)
        transformed.append(np.asarray(audio, dtype=np.float32))
    return dataset.with_waveforms(transformed, raw_waveforms=transformed, sample_rate=output_rate)


def experiment_plan(*, families=("noise", "sampling_rate", "boundaries"), matched=True,
                    lowband_noise=False, conditions=None):
    """Return training condition to held-out test conditions, in study order."""
    allowed = {"noise", "sampling_rate", "boundaries"}
    if not set(families) <= allowed:
        raise ValueError("Unknown perturbation family")
    all_conditions = study_conditions(lowband_noise=lowband_noise)
    selected = ([name for name, condition in all_conditions.items()
                 if condition.family in families] if conditions is None else list(conditions))
    if len(set(selected)) != len(selected) or any(name not in all_conditions for name in selected):
        raise ValueError("Conditions must be unique declared study conditions")
    plan = {"clean": ["clean"] + [name for name in selected if name != "clean"
                                     and all_conditions[name].family != "lowband_noise"]}
    if matched:
        for rate in (16000, 8000):
            name = f"rate_{rate}"
            if name in selected:
                plan[name] = [name]
        for noise_type in ("white", "pink"):
            tests = [name for name in selected if all_conditions[name].family == "noise"
                     and all_conditions[name].noise_type == noise_type]
            if tests:
                plan[f"{noise_type}_10dB"] = ["clean"] + tests
        if lowband_noise and "sampling_rate" in families and "noise" in families:
            for rate in (16000, 8000):
                train = f"rate_{rate}"
                if conditions is None:
                    tests = [name for name, condition in all_conditions.items()
                             if condition.family == "lowband_noise" and condition.rate == rate]
                else:
                    tests = [name for name in selected if all_conditions[name].family == "lowband_noise"
                             and all_conditions[name].rate == rate]
                if tests:
                    plan.setdefault(train, [train]).extend(tests)
    return plan


class RobustnessBackend(Protocol):
    def fit(self, dataset, output: Path, condition: str): ...
    def predict(self, dataset, fitted) -> np.ndarray: ...
    def baseline(self): ...


class CNNBackend:
    """Use saved clean folds and reuse their selected epochs for matched fits."""

    def __init__(self, model_directory, training_config=None):
        from .training import TrainingConfig
        self.directory = Path(model_directory)
        summary = json.loads((self.directory / "training_summary.json").read_text(encoding="utf-8"))
        self.summary = summary
        original = TrainingConfig(**summary["config"])
        self.config = original if training_config is None else training_config
        for key in summary["config"]:
            if key not in ("device", "resume") and getattr(self.config, key) != getattr(original, key):
                raise ValueError("Matched fits must retain the clean training configuration")
        self.fixed_epochs = {(int(run["seed"]), int(run["fold"])): int(run["final_epochs"])
                             for run in summary["runs"]}

    def validate(self, dataset):
        from .training import _fingerprint
        if self.summary["input_sha256"] != _fingerprint(dataset):
            raise ValueError("Robustness must use the clean model's original recording and fold alignment")
        if set(dataset.folds) != set(self.config.folds):
            raise ValueError("Clean models must cover all requested outer folds")

    def baseline(self):
        return self.directory

    def fit(self, dataset, output, condition):
        from .training import run_training
        run_training(dataset, output, self.config, fixed_epochs=self.fixed_epochs)
        return output

    def predict(self, dataset, fitted):
        from .training import _device, predict_oof
        directory = Path(fitted)
        summary = json.loads((directory / "training_summary.json").read_text(encoding="utf-8"))
        paths = [directory / run["checkpoint"] for run in summary["runs"]]
        result = predict_oof(dataset, paths, device=str(_device(self.config.device)),
                             batch_size=self.config.inference_batch_size)
        if not np.array_equal(result["selected_indices"], np.arange(len(dataset.rows))):
            raise ValueError("CNN checkpoints do not cover every requested outer fold")
        return result["probabilities"]


class ComparisonBackend:
    """Reuse selected reference-model parameters; local artifacts must be trusted."""

    def __init__(self, model_directory, bootstrap_replicates=2000):
        self.directory = Path(model_directory)
        self.bootstrap_replicates = bootstrap_replicates

    def baseline(self):
        return self.directory

    def fit(self, dataset, output, condition):
        from .comparisons import refit_comparison
        refit_comparison(dataset, self.directory, output, sample_rate=dataset.sample_rate,
                          bootstrap_replicates=self.bootstrap_replicates)
        return output

    def predict(self, dataset, fitted):
        from .comparisons import predict_comparison
        return predict_comparison(dataset, fitted, sample_rate=dataset.sample_rate)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def check_clean_reproduction(labels, reference_probabilities, current_probabilities, *, model="cnn"):
    """Check retrained clean predictions before reproducing a published analysis.

    Reference arrays must come from authorized original predictions with the
    same row alignment. This check is separate from evaluating a new dataset.
    """
    reference = np.asarray(reference_probabilities, dtype=np.float64)
    current = np.asarray(current_probabilities, dtype=np.float64)
    for values in (reference, current):
        if (values.shape != (len(labels), 3) or not np.isfinite(values).all()
                or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1)):
            raise ValueError("Clean prediction arrays must align with labels and contain valid probabilities")
    reference_prediction = np.asarray(CLASS_ORDER)[reference.argmax(axis=1)]
    current_prediction = np.asarray(CLASS_ORDER)[current.argmax(axis=1)]
    agreement = float(np.mean(reference_prediction == current_prediction))
    reference_f1 = classification_metrics(labels, reference_prediction)["macro_f1"]
    current_f1 = classification_metrics(labels, current_prediction)["macro_f1"]
    minimum, maximum = ((0.95, 0.010) if model == "cnn" else
                        (0.995, 0.005) if model == "mfcc_window_rf" else (1.0, 0.0))
    return {"argmax_agreement": agreement, "macro_f1_difference": current_f1 - reference_f1,
            "minimum_agreement": minimum, "maximum_f1_difference": maximum,
            "max_abs_probability_difference": float(np.abs(reference - current).max()),
            "accepted": agreement >= minimum and abs(current_f1 - reference_f1) <= maximum}


def run_robustness(dataset, output, *, model_directory=None, model="cnn", families=("noise", "sampling_rate", "boundaries"),
                   matched=True, lowband_noise=True, conditions=None, training_config=None,
                   bootstrap_replicates=2000, backend: RobustnessBackend | None = None,
                   reference_probabilities=None):
    """Evaluate original fold models and condition-matched refits without retuning.

    Outputs contain per-recording predictions and must remain local. The return
    value retains probability arrays for paired comparisons between model runs.
    """
    from .reporting import save_evaluation
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if backend is None:
        if model_directory is None:
            raise ValueError("A trained model directory is required")
        backend = (CNNBackend(model_directory, training_config) if model == "cnn"
                   else ComparisonBackend(model_directory, bootstrap_replicates))
    if hasattr(backend, "validate"):
        backend.validate(dataset)
    plan = experiment_plan(families=families, matched=matched,
                           lowband_noise=lowband_noise and model == "cnn", conditions=conditions)
    probabilities, results = {}, []
    clean_probabilities = None
    reproduction = {"reference_provided": False, "accepted": None}
    for train_condition, test_conditions in plan.items():
        LOGGER.info("Robustness model %s: training condition %s", model, train_condition)
        if train_condition == "clean":
            fitted = backend.baseline()
        else:
            training_data = transform_dataset(dataset, train_condition, model=model)
            fitted = backend.fit(training_data, output / "fitted" / train_condition, train_condition)
            del training_data
        for test_condition in test_conditions:
            LOGGER.info("Robustness model %s: train %s, test %s", model, train_condition, test_condition)
            test_data = transform_dataset(dataset, test_condition, model=model)
            proba = np.asarray(backend.predict(test_data, fitted), dtype=np.float64)
            if proba.shape != (len(dataset.rows), 3):
                raise ValueError("Model artifacts must cover every requested recording's outer fold")
            if train_condition == "clean" and test_condition == "clean" and reference_probabilities is not None:
                reproduction = {"reference_provided": True, **check_clean_reproduction(
                    dataset.labels, reference_probabilities, proba, model=model)}
                (output / "clean_reproduction_check.json").write_text(json.dumps(reproduction, indent=2), encoding="utf-8")
                if not reproduction["accepted"]:
                    raise ValueError("Clean prediction reproduction check failed; perturbation runs stopped")
            name = f"{train_condition}__{test_condition}"
            metadata = {"model": model, "training_condition": train_condition,
                        "test_condition": test_condition, "test_sample_rate": test_data.sample_rate,
                        "noise_seed": NOISE_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
                        "hyperparameter_selection": "retained from clean training",
                        "noise_per_epoch": "fixed waveform", "inference": "held-out outer folds",
                        "lowband_noise_order": "prepared segment, noise, downsample, upsample"}
            save_evaluation(dataset, proba, output / name, metadata=metadata,
                            bootstrap_replicates=bootstrap_replicates)
            predicted = np.asarray(CLASS_ORDER)[proba.argmax(axis=1)]
            if train_condition == "clean" and test_condition == "clean":
                clean_probabilities = proba
            clean_prediction = np.asarray(CLASS_ORDER)[clean_probabilities.argmax(axis=1)]
            delta = paired_subject_bootstrap(dataset.labels, predicted, clean_prediction, dataset.groups,
                                              n_bootstrap=bootstrap_replicates, seed=BOOTSTRAP_SEED)
            delta["direction"] = "condition_minus_clean_baseline"
            results.append({**metadata, "metrics": classification_metrics(dataset.labels, predicted),
                            "macro_f1_change": delta, "report_directory": name})
            probabilities[name] = proba
            del test_data
    summary = {"model": model, "plan": plan, "results": results,
               "bootstrap_replicates": bootstrap_replicates,
               "clean_reproduction": reproduction,
               "clinical_results_reproduced": False}
    (output / "robustness_summary.json").write_text(json.dumps(summary, indent=2, default=_json_value), encoding="utf-8")
    return {**summary, "probabilities": probabilities}


def paired_change_comparison(labels, groups, cnn_clean, cnn_condition, rf_clean, rf_condition,
                             *, bootstrap_replicates=2000):
    """CNN change minus RF change, with the same participant draws in all arms."""
    from sklearn.metrics import f1_score
    truth = np.asarray(labels)
    predicted = []
    for values in (cnn_clean, cnn_condition, rf_clean, rf_condition):
        values = np.asarray(values, dtype=np.float64)
        if (values.shape != (len(truth), 3) or not np.isfinite(values).all()
                or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1)):
            raise ValueError("All four prediction arrays must align and contain valid probabilities")
        predicted.append(np.asarray(CLASS_ORDER)[values.argmax(axis=1)])
    if not isinstance(bootstrap_replicates, int) or bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicates must be positive")

    def difference(indices):
        scores = [f1_score(truth[indices], pred[indices], labels=CLASS_ORDER,
                           average="macro", zero_division=0) for pred in predicted]
        return (scores[1] - scores[0]) - (scores[3] - scores[2])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = [difference(cluster_resample_indices(groups, rng)) for _ in range(bootstrap_replicates)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(difference(np.arange(len(truth)))), "ci_low": float(low),
            "ci_high": float(high), "direction": "cnn_change_minus_rf_change",
            "seed": BOOTSTRAP_SEED, "bootstrap_replicates": bootstrap_replicates,
            "interpretation": ("cnn_more_robust" if low > 0 else
                               "cnn_less_robust" if high < 0 else "interval_includes_zero")}


def run_robustness_comparison(dataset, output, *, cnn_directory, reference_directory,
                              families=("noise", "sampling_rate", "boundaries"), matched=True,
                              lowband_noise=True, conditions=None, training_config=None,
                              bootstrap_replicates=2000, cnn_reference_probabilities=None,
                              rf_reference_probabilities=None):
    """Run CNN and handcrafted RF arms and their paired robustness contrasts."""
    output = Path(output)
    cnn = run_robustness(dataset, output / "cnn", model_directory=cnn_directory,
                         families=families, matched=matched, lowband_noise=lowband_noise,
                         conditions=conditions, training_config=training_config,
                         bootstrap_replicates=bootstrap_replicates,
                         reference_probabilities=cnn_reference_probabilities)
    # Combined low-band/noise conditions were evaluated for the CNN only.
    rf_conditions = None if conditions is None else [name for name in conditions if "+" not in name]
    rf = run_robustness(dataset, output / "handcrafted_rf", model_directory=reference_directory,
                        model="handcrafted_rf", families=families, matched=matched,
                        lowband_noise=False, conditions=rf_conditions,
                        bootstrap_replicates=bootstrap_replicates,
                        reference_probabilities=rf_reference_probabilities)
    contrasts = []
    shared = cnn["probabilities"].keys() & rf["probabilities"].keys()
    baseline = "clean__clean"
    for condition in sorted(shared):
        contrast = paired_change_comparison(dataset.labels, dataset.groups,
                                             cnn["probabilities"][baseline], cnn["probabilities"][condition],
                                             rf["probabilities"][baseline], rf["probabilities"][condition],
                                             bootstrap_replicates=bootstrap_replicates)
        contrasts.append({"condition": condition, **contrast})
    summary = {"contrasts": contrasts,
               "primary_conditions": ["clean__rate_8000", "clean__white_10dB", "clean__symmetric_2s"],
               "direction": "cnn_change_minus_rf_change", "bootstrap_seed": BOOTSTRAP_SEED}
    (output / "paired_model_changes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"cnn": cnn, "handcrafted_rf": rf, **summary}
