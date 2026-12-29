"""Participant-independent comparison models and fixed-parameter refits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .audio import SAMPLE_RATE
from .representations import FeatureMatrix, extract_feature_matrix, pool_embedding_statistics
from .validation import CLASS_LABELS

DEFAULT_MODELS = (
    "handcrafted_rf", "duration_only", "without_duration", "mfcc_recording_rf",
    "logmel_recording_rf", "mfcc_window_rf", "logmel_window_rf", "handcrafted_window_rf",
)
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComparisonConfig:
    model_names: tuple[str, ...] = DEFAULT_MODELS
    inner_folds: int = 4
    n_jobs: int = 1
    quick: bool = False
    bootstrap_replicates: int = 2000


@dataclass(frozen=True)
class ModelSpec:
    name: str
    representation: str
    classifier: str
    protocol: str
    seed: int
    trees: int = 200


def model_spec(name: str, quick: bool = False) -> ModelSpec:
    original = {
        "handcrafted_logistic": "logistic", "handcrafted_svm": "svm",
        "handcrafted_rf": "rf", "handcrafted_extra_trees": "extra_trees", "handcrafted_hgb": "hgb",
    }
    if name in original:
        return ModelSpec(name, "handcrafted", original[name], "recording_nested", 42, 80 if quick else 200)
    diagnostic = {
        "duration_only": "duration", "without_duration": "without_duration",
        "without_duration_silence": "without_duration_silence", "balanced_rf": "handcrafted",
        "untuned_rf": "handcrafted",
    }
    if name in diagnostic:
        return ModelSpec(name, diagnostic[name], "rf", "fixed_sensitivity", 42, 100 if quick else 500)
    for representation in ("mfcc_recording", "logmel_recording", "egemaps_recording",
                           "mfcc_window", "logmel_window", "handcrafted_window", "egemaps_window"):
        for classifier in ("rf", "hgb"):
            if name == representation + "_" + classifier:
                return ModelSpec(name, representation, classifier, "generic_nested", 2042, 80 if quick else 200)
    for encoder in ("panns", "wavtokenizer"):
        for unit in ("window", "recording"):
            for classifier in ("lr", "rf"):
                if name == f"{encoder}_{unit}_{classifier}":
                    return ModelSpec(name, f"{encoder}_{unit}", classifier, "embedding_nested", 2042,
                                     80 if quick else 200)
    raise ValueError(f"Unknown comparison model: {name}")


def available_models() -> tuple[str, ...]:
    names = ["handcrafted_logistic", "handcrafted_svm", "handcrafted_rf", "handcrafted_extra_trees",
             "handcrafted_hgb", "duration_only", "without_duration", "without_duration_silence",
             "balanced_rf", "untuned_rf"]
    for representation in ("mfcc_recording", "logmel_recording", "egemaps_recording", "mfcc_window",
                           "logmel_window", "handcrafted_window", "egemaps_window"):
        names.extend(representation + "_" + classifier for classifier in ("rf", "hgb"))
    for encoder in ("panns", "wavtokenizer"):
        names.extend(f"{encoder}_{unit}_{classifier}" for unit in ("window", "recording") for classifier in ("lr", "rf"))
    return tuple(names)


def parameter_grid(spec: ModelSpec, quick: bool = False) -> list[dict]:
    """Preserve the original ordering used to break equal inner-CV scores."""
    if spec.protocol == "fixed_sensitivity":
        return [{"class_weight": "balanced_subsample" if spec.name == "balanced_rf" else None}]
    if spec.classifier in {"rf", "extra_trees"}:
        grid = {"max_depth": [None, 12], "min_samples_leaf": [1, 3], "class_weight": [None, "balanced_subsample"]}
    elif spec.classifier == "hgb":
        grid = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]}
    elif spec.classifier == "logistic":
        grid = {"C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"]}
    elif spec.classifier == "svm":
        grid = {"C": [1.0, 10.0], "gamma": ["scale", 0.01, 0.1], "class_weight": [None, "balanced"]}
    elif spec.classifier == "lr":
        grid = {"C": [0.001, 0.01, 0.1, 1.0], "class_weight": [None, "balanced"]}
    else:
        raise ValueError("Unsupported classifier")
    if quick:
        if spec.protocol == "recording_nested" and spec.classifier in {"logistic", "svm"}:
            grid = {key: ([1.0] if key == "C" else [values[0]]) for key, values in grid.items()}
        elif spec.protocol == "recording_nested" and spec.classifier == "hgb":
            grid = {"learning_rate": [0.1], "max_leaf_nodes": [31], "l2_regularization": [0.0]}
        else:
            grid = {key: [values[0]] for key, values in grid.items()}
    if spec.protocol == "recording_nested":
        return list(ParameterGrid(grid))
    keys = tuple(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[key] for key in keys))]


def _make_estimator(spec: ModelSpec, parameters: dict, n_jobs: int):
    if spec.classifier in {"rf", "extra_trees"}:
        cls = RandomForestClassifier if spec.classifier == "rf" else ExtraTreesClassifier
        return cls(n_estimators=spec.trees, max_features="sqrt", random_state=spec.seed, n_jobs=n_jobs, **parameters)
    if spec.classifier == "hgb":
        kwargs = {"early_stopping": False} if spec.protocol == "generic_nested" else {}
        return HistGradientBoostingClassifier(max_iter=200, random_state=spec.seed, **kwargs, **parameters)
    if spec.classifier in {"logistic", "lr"}:
        kwargs = {key: value for key, value in parameters.items() if not (spec.classifier == "lr" and key == "class_weight")}
        return LogisticRegression(max_iter=3000, solver="lbfgs", random_state=spec.seed, **kwargs)
    if spec.classifier == "svm":
        return SVC(probability=True, random_state=spec.seed, **parameters)
    raise ValueError("Unsupported classifier")


def recording_balanced_factor(labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    totals = np.bincount(labels, weights=weights, minlength=3)
    if np.any(totals == 0):
        raise ValueError("Each training partition must contain every class")
    return (totals.sum() / (3 * totals))[labels]


def _fit_model(spec: ModelSpec, parameters: dict, matrix: FeatureMatrix, labels: np.ndarray,
               train_records: np.ndarray, n_jobs: int) -> dict:
    positions = matrix.recording_indices
    train_units = np.flatnonzero(np.isin(positions, train_records))
    if set(labels[train_records].tolist()) != {0, 1, 2}:
        raise ValueError("Each training partition must contain L, LD and NoM")
    counts = np.bincount(positions, minlength=len(labels))
    weights = 1.0 / counts[positions[train_units]]
    unit_labels = labels[positions[train_units]]
    original = spec.protocol in {"recording_nested", "fixed_sensitivity"}
    if spec.classifier == "lr" and parameters.get("class_weight") == "balanced":
        weights *= recording_balanced_factor(unit_labels, weights)
    sample_weights = None if original else weights
    scaler = StandardScaler().fit(matrix.values[train_units]) if spec.classifier in {"logistic", "svm", "lr"} else None
    train_values = matrix.values[train_units] if scaler is None else scaler.transform(matrix.values[train_units])
    estimator = _make_estimator(spec, parameters, n_jobs)
    estimator.fit(train_values, unit_labels, sample_weight=sample_weights)
    return {"estimator": estimator, "scaler": scaler}


def _predict_model(fitted: dict, matrix: FeatureMatrix, records: np.ndarray) -> np.ndarray:
    positions = matrix.recording_indices
    unit_indices = np.flatnonzero(np.isin(positions, records))
    values = matrix.values[unit_indices]
    if fitted["scaler"] is not None:
        values = fitted["scaler"].transform(values)
    estimator = fitted["estimator"]
    raw = estimator.predict_proba(values)
    classes = list(estimator.classes_)
    if set(classes) != {0, 1, 2}:
        raise ValueError("A fitted comparison model does not contain all declared classes")
    probabilities = raw[:, [classes.index(index) for index in range(3)]]
    remap = {int(position): index for index, position in enumerate(records)}
    recording_rows = np.asarray([remap[int(position)] for position in positions[unit_indices]], dtype=np.int64)
    total = np.zeros((len(records), 3), dtype=np.float64)
    counts = np.zeros(len(records), dtype=np.int64)
    np.add.at(total, recording_rows, probabilities)
    np.add.at(counts, recording_rows, 1)
    if np.any(counts == 0):
        raise ValueError("Missing feature units during prediction")
    return total / counts[:, None]


def _predict_decisions(fitted: dict, matrix: FeatureMatrix, records: np.ndarray) -> np.ndarray:
    """Use an estimator's decision rule for a recording-level representation."""
    if matrix.unit != "recording":
        raise ValueError("Direct estimator decisions require recording features")
    positions = matrix.recording_indices
    units = np.asarray([np.flatnonzero(positions == record)[0] for record in records])
    values = matrix.values[units]
    if fitted["scaler"] is not None:
        values = fitted["scaler"].transform(values)
    return np.asarray(fitted["estimator"].predict(values), dtype=np.int64)


def _labels(dataset) -> np.ndarray:
    labels = np.asarray(dataset.labels)
    if not np.isin(labels, CLASS_LABELS).all():
        raise ValueError("The dataset contains an undeclared class")
    return np.asarray([CLASS_LABELS.index(str(label)) for label in labels], dtype=np.int64)


def _validate_dataset(dataset, inner_folds: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels, groups, folds = _labels(dataset), np.asarray(dataset.groups), np.asarray(dataset.folds)
    if not (len(labels) == len(groups) == len(folds) == len(dataset.rows)) or len(labels) == 0:
        raise ValueError("Dataset labels, participant groups and folds must align")
    if folds.dtype.kind not in "iu" or not np.isin(folds, [1, 2, 3, 4, 5]).all():
        raise ValueError("Outer folds must be integers from 1 to 5")
    if len(np.unique(folds)) < 2:
        raise ValueError("At least two outer folds are required")
    for group in np.unique(groups):
        if len(np.unique(folds[groups == group])) != 1:
            raise ValueError("A participant occurs in more than one outer fold")
    if inner_folds is not None and (isinstance(inner_folds, bool) or inner_folds < 2):
        raise ValueError("At least two inner folds are required")
    return labels, groups, folds


def _matrix_for(dataset, representation: str, supplied: dict | None, *, waveforms=None,
                sample_rate: int | None = None) -> FeatureMatrix:
    def supplied_matrix(name):
        matrix = supplied[name].validate_for(dataset)
        expected_unit = "window" if name.endswith("_window") else "recording"
        if matrix.representation != name or matrix.unit != expected_unit:
            raise ValueError("Supplied feature representation and unit do not match the selected model")
        return matrix

    if supplied and representation in supplied:
        return supplied_matrix(representation)
    if representation.endswith("_recording") and representation.startswith(("panns_", "wavtokenizer_")):
        key = representation.removesuffix("_recording") + "_window"
        if supplied and key in supplied:
            return pool_embedding_statistics(supplied_matrix(key)).validate_for(dataset)
    if representation.startswith(("panns_", "wavtokenizer_")):
        raise ValueError(f"Supply extracted local features for {representation}; pretrained weights are not downloaded")
    return extract_feature_matrix(dataset, representation, waveforms=waveforms, sample_rate=sample_rate)


def _save_model(directory: Path, fold: int, fitted: dict, spec: ModelSpec, parameters: dict,
                matrix: FeatureMatrix, sample_rate: int, train_records: np.ndarray,
                training_groups: np.ndarray) -> None:
    artifact = {**fitted, "spec": asdict(spec), "parameters": parameters, "outer_fold": int(fold),
                "feature_names": matrix.names, "sample_rate_hz": int(sample_rate),
                "training_recording_ids": [matrix.recording_ids[index] for index in train_records]
                if matrix.recording_ids else [], "training_participant_ids": sorted(set(training_groups.tolist()))}
    joblib.dump(artifact, directory / f"fold_{fold}.joblib")


def _load_model(path: Path) -> dict:
    """Load only locally generated, trusted artifacts: joblib files can execute code."""
    artifact = joblib.load(path)
    required = {"estimator", "scaler", "spec", "parameters", "outer_fold", "feature_names", "sample_rate_hz",
                "training_recording_ids", "training_participant_ids"}
    if not isinstance(artifact, dict) or set(artifact) != required:
        raise ValueError("Comparison artifact does not match the expected format")
    ModelSpec(**artifact["spec"])
    return artifact


def run_comparisons(dataset, output: str | Path, config: ComparisonConfig | None = None,
                    *, feature_matrices: dict[str, FeatureMatrix] | None = None) -> dict:
    """Select parameters within outer-training participants, then predict held-out recordings."""
    from .reporting import save_evaluation

    settings = ComparisonConfig() if config is None else config
    if not settings.model_names or len(set(settings.model_names)) != len(settings.model_names):
        raise ValueError("Choose at least one unique comparison model")
    labels, groups, folds = _validate_dataset(dataset, settings.inner_folds)
    if isinstance(settings.n_jobs, bool) or settings.n_jobs == 0:
        raise ValueError("n_jobs must be nonzero")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    results = {}
    cache = {} if feature_matrices is None else dict(feature_matrices)
    for name in settings.model_names:
        spec = model_spec(name, settings.quick)
        LOGGER.info("Comparison %s: extracting %s", name, spec.representation)
        matrix = _matrix_for(dataset, spec.representation, cache)
        cache[spec.representation] = matrix
        model_dir = destination / name
        model_dir.mkdir(parents=True, exist_ok=True)
        probabilities = np.full((len(labels), 3), np.nan, dtype=np.float64)
        decisions = np.full(len(labels), -1, dtype=np.int64)
        selections = []
        grid = parameter_grid(spec, settings.quick)
        for fold in sorted(np.unique(folds).tolist()):
            LOGGER.info("Comparison %s: outer fold %s", name, fold)
            train = np.flatnonzero(folds != fold)
            test = np.flatnonzero(folds == fold)
            if len(set(groups[train])) < settings.inner_folds and spec.protocol != "fixed_sensitivity":
                raise ValueError("Not enough outer-training participants for the requested inner folds")
            if spec.protocol == "fixed_sensitivity":
                best, scores = 0, None
            else:
                splitter = StratifiedGroupKFold(n_splits=settings.inner_folds, shuffle=True, random_state=spec.seed + int(fold))
                splits = list(splitter.split(np.zeros(len(train)), labels[train], groups[train]))
                scores = np.zeros((len(grid), len(splits)), dtype=np.float64)
                for inner_index, (inner_train, inner_validation) in enumerate(splits):
                    LOGGER.info("Comparison %s: outer fold %s, inner fold %s/%s", name, fold,
                                inner_index + 1, len(splits))
                    fit_records, validation_records = train[inner_train], train[inner_validation]
                    if set(groups[fit_records]) & set(groups[validation_records]):
                        raise ValueError("Participant overlap in an inner split")
                    for grid_index, parameters in enumerate(grid):
                        fitted = _fit_model(spec, parameters, matrix, labels, fit_records, settings.n_jobs)
                        predicted = (_predict_decisions(fitted, matrix, validation_records) if spec.classifier == "svm"
                                     else _predict_model(fitted, matrix, validation_records).argmax(1))
                        declared = None if spec.protocol == "recording_nested" else [0, 1, 2]
                        scores[grid_index, inner_index] = f1_score(labels[validation_records], predicted,
                                                                 labels=declared, average="macro", zero_division=0)
                best = int(np.argmax(scores.mean(axis=1)))
            parameters = grid[best]
            LOGGER.info("Comparison %s: outer fold %s selected %s", name, fold, parameters)
            fitted = _fit_model(spec, parameters, matrix, labels, train, settings.n_jobs)
            probabilities[test] = _predict_model(fitted, matrix, test)
            decisions[test] = (_predict_decisions(fitted, matrix, test) if spec.classifier == "svm"
                               else probabilities[test].argmax(1))
            _save_model(model_dir, int(fold), fitted, spec, parameters, matrix,
                        getattr(dataset, "sample_rate", SAMPLE_RATE), train, groups[train])
            selections.append({"outer_fold": int(fold), "parameters": parameters,
                               "mean_inner_macro_f1": None if scores is None else float(scores[best].mean()),
                               "grid_mean_macro_f1": None if scores is None else scores.mean(axis=1).tolist(),
                               "training_recordings": len(train), "test_recordings": len(test),
                               "training_participants": len(set(groups[train])), "test_participants": len(set(groups[test]))})
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Comparison prediction coverage is incomplete")
        metadata = {"model": asdict(spec), "configuration": asdict(settings), "selection": selections,
                    "representation": matrix.representation, "feature_names": list(matrix.names),
                    "feature_provenance": matrix.provenance,
                    "study_settings": not settings.quick and settings.inner_folds == 4 and set(np.unique(folds)) == {1, 2, 3, 4, 5}}
        (model_dir / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        report_options = {"predictions": np.asarray(CLASS_LABELS)[decisions]} if spec.classifier == "svm" else {}
        results[name] = save_evaluation(dataset, probabilities, model_dir, metadata=metadata,
                                        bootstrap_replicates=settings.bootstrap_replicates, **report_options)
        LOGGER.info("Comparison %s: completed", name)
    summary = {"models": results, "configuration": asdict(settings)}
    (destination / "comparisons.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def predict_comparison(dataset, model_directory: str | Path, *, waveforms=None,
                       sample_rate: int | None = None, feature_matrices: dict[str, FeatureMatrix] | None = None) -> np.ndarray:
    """Predict each recording with its held-out-fold artifact, using trusted local model files."""
    labels, groups, folds = _validate_dataset(dataset)
    directory = Path(model_directory)
    probabilities = np.full((len(labels), 3), np.nan)
    matrix = None
    for fold in sorted(np.unique(folds).tolist()):
        artifact = _load_model(directory / f"fold_{fold}.joblib")
        spec = ModelSpec(**artifact["spec"])
        if artifact["outer_fold"] != fold:
            raise ValueError("Comparison artifact outer fold does not match its file")
        if matrix is None:
            matrix = _matrix_for(dataset, spec.representation, feature_matrices,
                                 waveforms=waveforms, sample_rate=sample_rate)
        if tuple(artifact["feature_names"]) != matrix.names:
            raise ValueError("Feature columns differ from the trained comparison artifact")
        test = np.flatnonzero(folds == fold)
        if set(groups[test]) & set(artifact["training_participant_ids"]):
            raise ValueError("Prediction participants overlap the artifact's training partition")
        probabilities[test] = _predict_model(artifact, matrix, test)
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Comparison prediction coverage is incomplete")
    return probabilities


def refit_comparison(dataset, reference_directory: str | Path, output: str | Path, *, waveforms=None,
                     sample_rate: int | None = None, feature_matrices: dict[str, FeatureMatrix] | None = None,
                     n_jobs: int = 1, bootstrap_replicates: int = 2000) -> dict:
    """Refit clean-selected settings on transformed inputs without a new parameter search."""
    from .reporting import save_evaluation

    labels, groups, folds = _validate_dataset(dataset)
    source, destination = Path(reference_directory), Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    probabilities = np.full((len(labels), 3), np.nan)
    matrix, selections = None, []
    rate = getattr(dataset, "sample_rate", SAMPLE_RATE) if sample_rate is None else sample_rate
    for fold in sorted(np.unique(folds).tolist()):
        LOGGER.info("Fixed comparison refit: outer fold %s", fold)
        clean = _load_model(source / f"fold_{fold}.joblib")
        if clean["outer_fold"] != fold:
            raise ValueError("Clean artifact outer fold does not match its file")
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        current_train_ids = {str(dataset.rows[index]["recording_id"]) for index in train}
        if (set(clean["training_recording_ids"]) != current_train_ids
                or set(clean["training_participant_ids"]) != set(groups[train])):
            raise ValueError("Fixed refit must preserve the clean parameter-selection recording and participant partitions")
        spec = ModelSpec(**clean["spec"])
        if matrix is None:
            matrix = _matrix_for(dataset, spec.representation, feature_matrices,
                                 waveforms=waveforms, sample_rate=rate)
        if tuple(clean["feature_names"]) != matrix.names:
            raise ValueError("Transformed feature columns differ from the clean model")
        fitted = _fit_model(spec, clean["parameters"], matrix, labels, train, n_jobs)
        probabilities[test] = _predict_model(fitted, matrix, test)
        _save_model(destination, int(fold), fitted, spec, clean["parameters"], matrix, rate, train, groups[train])
        selections.append({"outer_fold": int(fold), "parameters": clean["parameters"],
                           "training_participants": len(set(groups[train])), "selection": "reused_clean_parameters"})
    metadata = {"model": asdict(spec), "selection": selections, "sample_rate_hz": rate,
                "representation": matrix.representation, "feature_names": list(matrix.names),
                "feature_provenance": matrix.provenance, "selection_repeated": False}
    (destination / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return save_evaluation(dataset, probabilities, destination, metadata=metadata,
                           bootstrap_replicates=bootstrap_replicates)


fit_comparison_fixed = refit_comparison
