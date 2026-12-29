"""Save local predictions and recording-level evaluation summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from .metrics import classification_metrics, probability_calibration, swallowing_detection_metrics, subject_clustered_bootstrap
from .validation import CLASS_LABELS

PROBABILITY_COLUMNS = tuple("prob_" + label for label in CLASS_LABELS)
PREDICTION_COLUMNS = (
    "recording_id", "participant_id", "label", "outer_fold", "prediction",
    *PROBABILITY_COLUMNS,
)


def json_safe(value):
    """Represent undefined statistics as JSON null rather than nonstandard NaN."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: str | Path, value) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_probabilities(probabilities, count: int) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != (count, len(CLASS_LABELS)):
        raise ValueError("Probabilities must align with recordings and have columns L, LD, NoM")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Probabilities must be finite values from zero to one")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Each probability row must sum to one")
    return values


def macro_auroc(labels, probabilities) -> float:
    truth = np.asarray(labels)
    if len(np.unique(truth)) != len(CLASS_LABELS):
        return float("nan")
    target = np.column_stack([truth == label for label in CLASS_LABELS])
    return float(roc_auc_score(target, probabilities, average="macro", multi_class="ovr"))


def validate_predictions(predictions, probabilities) -> np.ndarray:
    if predictions is None:
        return np.asarray(CLASS_LABELS)[np.asarray(probabilities).argmax(axis=1)]
    values = np.asarray(predictions)
    if values.shape != (len(probabilities),) or not np.isin(values, CLASS_LABELS).all():
        raise ValueError("Predictions must be aligned labels from L, LD, NoM")
    return values


def _confusion_metrics(truth_indices, predicted_indices) -> dict[str, float]:
    matrix = np.bincount(truth_indices * 3 + predicted_indices, minlength=9).reshape(3, 3)
    support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    correct = matrix.diagonal()
    recall = np.divide(correct, support, out=np.zeros(3, dtype=float), where=support != 0)
    denominator = support + predicted_support
    f1 = np.divide(2 * correct, denominator, out=np.zeros(3, dtype=float), where=denominator != 0)
    return {
        "accuracy": float(correct.sum() / matrix.sum()),
        "balanced_accuracy": float(recall[support != 0].mean()),
        "macro_f1": float(f1.mean()),
    }


def _activity_balanced_accuracy(truth, predicted) -> float:
    recalls = []
    for label in ("L", "LD"):
        members = np.asarray(truth) == label
        if not members.any():
            return float("nan")
        recalls.append(float(np.mean(np.asarray(predicted)[members] == label)))
    return float(np.mean(recalls))


def bootstrap_intervals(labels, probabilities, groups, *, predictions=None, replicates=2000, seed=2042) -> dict:
    """Use shared participant draws for accuracy, balanced accuracy, F1 and AUC."""
    if isinstance(replicates, bool) or not isinstance(replicates, (int, np.integer)) or replicates < 0:
        raise ValueError("Bootstrap replicates must be a nonnegative integer")
    if replicates == 0:
        return {}
    truth = np.asarray(labels)
    values = validate_probabilities(probabilities, len(truth))
    identifiers = np.asarray(groups)
    if identifiers.shape != truth.shape or len(truth) == 0:
        raise ValueError("Participant identifiers must align with nonempty labels")
    participants = list(dict.fromkeys(identifiers.tolist()))
    members = [np.flatnonzero(identifiers == group) for group in participants]
    truth_indices = np.asarray([CLASS_LABELS.index(label) for label in truth])
    labels_predicted = validate_predictions(predictions, values)
    predicted = np.asarray([CLASS_LABELS.index(label) for label in labels_predicted])
    point = {**_confusion_metrics(truth_indices, predicted), "macro_auroc": macro_auroc(truth, values)}
    samples = {metric: [] for metric in point}
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        draw = rng.integers(0, len(members), size=len(members))
        rows = np.concatenate([members[index] for index in draw])
        result = _confusion_metrics(truth_indices[rows], predicted[rows])
        result["macro_auroc"] = macro_auroc(truth[rows], values[rows])
        for metric, estimate in result.items():
            samples[metric].append(estimate)
    result = {}
    for metric, estimates in samples.items():
        finite = np.asarray(estimates)[np.isfinite(estimates)]
        low, high = np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
        result[metric] = {
            "estimate": point[metric], "ci_low": float(low), "ci_high": float(high),
            "confidence": 0.95, "replicates": int(replicates), "valid_replicates": len(finite),
        }
    return result


def summarize_predictions(dataset, probabilities, *, predictions=None, bootstrap_replicates=2000) -> dict:
    values = validate_probabilities(probabilities, len(dataset.rows))
    truth = dataset.labels
    predicted = validate_predictions(predictions, values)
    report = {
        "recordings": len(truth), "participants": len(np.unique(dataset.groups)),
        "outer_folds": sorted(np.unique(dataset.folds).tolist()),
        "class_order": list(CLASS_LABELS),
        "classification": classification_metrics(truth, predicted),
        "macro_auroc": macro_auroc(truth, values),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=CLASS_LABELS).tolist(),
        "swallowing_detection": swallowing_detection_metrics(truth, predicted),
        "calibration": probability_calibration(truth, values),
        "confidence_intervals": bootstrap_intervals(
            truth, values, dataset.groups, predictions=predicted, replicates=bootstrap_replicates,
        ),
    }
    durations = np.asarray(dataset.reference_durations_seconds)
    bounds = dataset.duration_control_bounds
    selected = (np.zeros(len(truth), dtype=bool) if bounds is None else
                np.isin(truth, ("L", "LD")) & (durations >= bounds[0]) & (durations <= bounds[1]))
    duration_report = {
        "method": "intersection of full-cohort L and LD fifth-to-ninety-fifth percentile intervals",
        "minimum_seconds": None if bounds is None else bounds[0],
        "maximum_seconds": None if bounds is None else bounds[1],
        "recordings": int(selected.sum()), "participants": len(np.unique(dataset.groups[selected])),
    }
    if selected.any():
        metrics = classification_metrics(truth[selected], predicted[selected])
        duration_report["accuracy"] = metrics["accuracy"]
        duration_report["balanced_accuracy"] = _activity_balanced_accuracy(truth[selected], predicted[selected])
        if bootstrap_replicates:
            duration_report["balanced_accuracy_confidence_interval"] = subject_clustered_bootstrap(
                truth[selected], predicted[selected], dataset.groups[selected],
                metric=_activity_balanced_accuracy, n_bootstrap=bootstrap_replicates,
            )
    report["duration_control"] = duration_report
    return json_safe(report)


def write_predictions(dataset, probabilities, path: str | Path, *, predictions=None) -> None:
    values = validate_probabilities(probabilities, len(dataset.rows))
    predicted = validate_predictions(predictions, values)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        for row, probabilities_row, label in zip(dataset.rows, values, predicted):
            record = {key: row[key] for key in PREDICTION_COLUMNS[:4]}
            record["prediction"] = str(label)
            record.update(zip(PROBABILITY_COLUMNS, probabilities_row.tolist()))
            writer.writerow(record)


def read_predictions(dataset, path: str | Path, *, return_predictions=False):
    """Align a local prediction file by recording ID and verify its labels/folds."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(PREDICTION_COLUMNS).issubset(reader.fieldnames):
            raise ValueError("Prediction file is missing identity, label, fold or probability columns")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Prediction column names must be unique")
        rows = list(reader)
        if any(None in row or any(row.get(column) is None for column in PREDICTION_COLUMNS) for row in rows):
            raise ValueError("Prediction rows must match their header")
    records = {row["recording_id"]: row for row in rows}
    if len(records) != len(rows) or set(records) != set(dataset.recording_ids):
        raise ValueError("Prediction recording IDs must match the dataset exactly once")
    values = []
    for expected in dataset.rows:
        actual = records[expected["recording_id"]]
        for key in ("participant_id", "label", "outer_fold"):
            if str(expected[key]) != actual[key]:
                raise ValueError("Prediction metadata disagree with the manifest")
        values.append([float(actual[column]) for column in PROBABILITY_COLUMNS])
    probabilities = validate_probabilities(values, len(dataset.rows))
    predicted = validate_predictions([records[row["recording_id"]]["prediction"] for row in dataset.rows], probabilities)
    return (probabilities, predicted) if return_predictions else probabilities


def save_evaluation(dataset, probabilities, output, metadata=None, bootstrap_replicates=2000, *, predictions=None) -> dict:
    """Save local per-recording predictions and aggregate metrics in one folder."""
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    report = summarize_predictions(dataset, probabilities, predictions=predictions, bootstrap_replicates=bootstrap_replicates)
    if metadata is not None:
        report["run"] = json_safe(metadata)
    write_predictions(dataset, probabilities, directory / "predictions.csv", predictions=predictions)
    write_json(directory / "metrics.json", report)
    return report
