"""Recording-level metrics and participant-clustered confidence intervals."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

CLASS_LABELS = ("L", "LD", "NoM")
ScalarMetric = Callable[[np.ndarray, np.ndarray], float]


def _label_pair(y_true: Sequence[str], y_pred: Sequence[str], labels=CLASS_LABELS):
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    if truth.ndim != 1 or prediction.ndim != 1 or len(truth) != len(prediction):
        raise ValueError("Truth and predictions must be aligned one-dimensional arrays.")
    if len(truth) == 0:
        raise ValueError("At least one recording is required.")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Class labels must be non-empty and unique.")
    if not np.isin(truth, labels).all() or not np.isin(prediction, labels).all():
        raise ValueError("Truth and predictions contain an undeclared class label.")
    return truth, prediction


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    """Compute three-class metrics in the fixed order L, LD, NoM.

    Macro F1 includes all three declared classes; unsupported classes contribute
    zero. Balanced accuracy averages recall over classes present in ``y_true``.
    Undefined per-class precision or recall is reported as zero.
    """
    truth, prediction = _label_pair(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=CLASS_LABELS, zero_division=0
    )
    present = support > 0
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(recall[present].mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "classes": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(CLASS_LABELS)
        },
    }


def swallowing_detection_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    """Treat L and LD as activity and NoM as the negative class.

    A ratio with no observations in its denominator is NaN, rather than an
    apparently perfect or failed result for an unobserved class.
    """
    truth, prediction = _label_pair(y_true, y_pred)
    positive = truth != "NoM"
    detected = prediction != "NoM"
    tp = int(np.sum(positive & detected))
    tn = int(np.sum(~positive & ~detected))
    fp = int(np.sum(~positive & detected))
    fn = int(np.sum(positive & ~detected))

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else float("nan")

    return {
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "precision": ratio(tp, tp + fp),
        "negative_predictive_value": ratio(tn, tn + fn),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def _participant_groups(participant_ids, expected_length=None):
    identifiers = np.asarray(participant_ids, dtype=object)
    if identifiers.ndim != 1 or len(identifiers) == 0:
        raise ValueError("Participant identifiers must be a non-empty one-dimensional array.")
    if expected_length is not None and len(identifiers) != expected_length:
        raise ValueError("Participant identifiers must align with the recordings.")
    if any(not isinstance(value, str) or not value.strip() for value in identifiers):
        raise ValueError("Participant identifiers must be non-empty strings.")
    # Preserve first appearance, which makes the random stream reproducible.
    participants = list(dict.fromkeys(identifiers.tolist()))
    return [np.flatnonzero(identifiers == participant) for participant in participants]


def cluster_resample_indices(participant_ids: Sequence[str], rng: np.random.Generator) -> np.ndarray:
    """Sample participants with replacement and retain all their recordings."""
    groups = _participant_groups(participant_ids)
    sampled = rng.integers(0, len(groups), size=len(groups))
    return np.concatenate([groups[index] for index in sampled])


def _bootstrap_settings(n_bootstrap, confidence):
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one.")


def _interval(estimate, samples, confidence):
    finite = np.asarray(samples, dtype=float)
    finite = finite[np.isfinite(finite)]
    tail = (1 - confidence) / 2
    low, high = np.quantile(finite, [tail, 1 - tail]) if len(finite) else (np.nan, np.nan)
    return {
        "estimate": float(estimate),
        "ci_low": float(low),
        "ci_high": float(high),
        "confidence": float(confidence),
        "replicates": len(samples),
        "valid_replicates": len(finite),
    }


def _macro_f1(truth, prediction):
    return classification_metrics(truth, prediction)["macro_f1"]


def subject_clustered_bootstrap(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    participant_ids: Sequence[str],
    *,
    metric: ScalarMetric | None = None,
    n_bootstrap: int = 2000,
    seed: int = 2042,
    confidence: float = 0.95,
) -> dict:
    """Return a percentile interval from participant-clustered resamples.

    The default scalar metric is macro F1. Non-finite replicate estimates are
    omitted from interval calculation and counted in ``valid_replicates``.
    If every replicate is undefined, both interval bounds are NaN.
    """
    truth, prediction = _label_pair(y_true, y_pred)
    groups = _participant_groups(participant_ids, len(truth))
    _bootstrap_settings(n_bootstrap, confidence)
    score = _macro_f1 if metric is None else metric
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_bootstrap):
        draw = rng.integers(0, len(groups), size=len(groups))
        indices = np.concatenate([groups[index] for index in draw])
        samples.append(float(score(truth[indices], prediction[indices])))
    return _interval(score(truth, prediction), samples, confidence)


def paired_subject_bootstrap(
    y_true: Sequence[str],
    reference_predictions: Sequence[str],
    comparison_predictions: Sequence[str],
    participant_ids: Sequence[str],
    *,
    metric: ScalarMetric | None = None,
    n_bootstrap: int = 2000,
    seed: int = 2042,
    confidence: float = 0.95,
) -> dict:
    """Estimate reference-minus-comparison using the same participant draws.

    Recordings must be aligned across both prediction arrays. The returned
    interval describes the paired difference, not two independent intervals.
    """
    truth, reference = _label_pair(y_true, reference_predictions)
    _, comparison = _label_pair(y_true, comparison_predictions)
    groups = _participant_groups(participant_ids, len(truth))
    _bootstrap_settings(n_bootstrap, confidence)
    score = _macro_f1 if metric is None else metric
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_bootstrap):
        draw = rng.integers(0, len(groups), size=len(groups))
        indices = np.concatenate([groups[index] for index in draw])
        samples.append(float(score(truth[indices], reference[indices]) - score(truth[indices], comparison[indices])))
    estimate = score(truth, reference) - score(truth, comparison)
    return {**_interval(estimate, samples, confidence), "direction": "reference_minus_comparison"}


def probability_calibration(y_true: Sequence[str], probabilities, *, n_bins: int = 10) -> dict:
    """Return multiclass Brier score and equal-width confidence ECE.

    Columns must follow L, LD, NoM. Brier score is the mean sum of squared
    probability errors across classes. Bins are right-closed; the first also
    includes zero, matching the study's confidence-bin convention.
    """
    truth = np.asarray(y_true)
    values = np.asarray(probabilities, dtype=float)
    if truth.ndim != 1 or len(truth) == 0 or not np.isin(truth, CLASS_LABELS).all():
        raise ValueError("Truth must be a non-empty one-dimensional array of declared labels.")
    if values.shape != (len(truth), len(CLASS_LABELS)):
        raise ValueError("Probabilities must have one row per recording and three class columns.")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Probabilities must be finite values between zero and one.")
    if not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Each probability row must sum to one.")
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    target = np.column_stack([truth == label for label in CLASS_LABELS]).astype(float)
    confidence_values = values.max(axis=1)
    predicted = np.asarray(CLASS_LABELS)[values.argmax(axis=1)]
    correct = predicted == truth
    ece = 0.0
    for index in range(n_bins):
        low, high = index / n_bins, (index + 1) / n_bins
        members = (confidence_values > low) & (confidence_values <= high)
        if index == 0:
            members = (confidence_values >= low) & (confidence_values <= high)
        if members.any():
            ece += members.mean() * abs(correct[members].mean() - confidence_values[members].mean())
    return {
        "brier_score": float(np.square(values - target).sum(axis=1).mean()),
        "expected_calibration_error": float(ece),
        "mean_confidence": float(confidence_values.mean()),
        "accuracy": float(correct.mean()),
        "bins": int(n_bins),
    }
