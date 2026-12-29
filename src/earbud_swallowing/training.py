"""Subject-independent nested training of the fixed-window convolutional model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.nn import functional as F

from .audio import SAMPLE_RATE, loop_tile, validate_audio
from .features import CLASS_ORDER, WINDOW_FRAMES, logmel, window_starts
from .model import SwallowCNN

LOGGER = logging.getLogger(__name__)
CHECKPOINT_FORMAT = "fixed-window-cnn"


@dataclass(frozen=True)
class TrainingConfig:
    """Study settings; reduced epochs, folds, or seeds are diagnostic runs."""

    seeds: tuple[int, ...] = (0, 1, 2)
    folds: tuple[int, ...] = (1, 2, 3, 4, 5)
    max_epochs: int = 60
    inner_splits: int = 4
    split_seed: int = 42
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gain_db: float = 6.0
    time_mask_fraction: float = 0.10
    frequency_mask_max: int = 8
    inference_batch_size: int = 512
    mixed_precision: bool = True
    cudnn_benchmark: bool = True
    device: str = "auto"
    resume: bool = True

    def __post_init__(self):
        for name in ("seeds", "folds"):
            values = tuple(getattr(self, name))
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be nonempty and contain no duplicates")
            if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in values):
                raise ValueError(f"{name} must contain integers")
            object.__setattr__(self, name, tuple(int(v) for v in values))
        if any(seed < 0 for seed in self.seeds):
            raise ValueError("Seeds must be nonnegative")
        if any(fold not in range(1, 6) for fold in self.folds):
            raise ValueError("Outer folds must be numbered 1 through 5")
        for name in ("max_epochs", "batch_size", "inference_batch_size", "inner_splits"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.inner_splits < 2:
            raise ValueError("At least two inner folds are required")
        if not isinstance(self.split_seed, int) or self.split_seed < 0:
            raise ValueError("split_seed must be a nonnegative integer")
        for name in ("learning_rate", "weight_decay", "gain_db", "time_mask_fraction"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0 or self.time_mask_fraction > 1:
            raise ValueError("Learning rate must be positive and time mask fraction at most one")
        if not isinstance(self.frequency_mask_max, int) or not 0 <= self.frequency_mask_max <= 64:
            raise ValueError("frequency_mask_max must be an integer between 0 and 64")


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Training and inference support CPU or CUDA devices")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


class SpectrogramStore:
    """Original full-frame statistics and model windows for prepared waveforms."""

    def __init__(self, waveforms, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        arrays, tiled = [], {}
        for index, waveform in enumerate(waveforms):
            audio = validate_audio(waveform)
            arrays.append(logmel(audio))
            if len(audio) < 4 * SAMPLE_RATE:
                tiled[index] = logmel(loop_tile(audio, 4 * SAMPLE_RATE))[:, :WINDOW_FRAMES]
        if not arrays:
            raise ValueError("At least one recording is required")
        self.lengths = np.array([a.shape[1] for a in arrays], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)[:-1]])
        self.row_sum = np.stack([a.sum(axis=1, dtype=np.float64) for a in arrays])
        self.row_sq = np.stack([(a.astype(np.float64) ** 2).sum(axis=1) for a in arrays])
        self.data = torch.from_numpy(np.concatenate(arrays, axis=1)).to(self.device)
        self.tiled = {i: torch.from_numpy(a).to(self.device) for i, a in tiled.items()}

    def norm_stats(self, indices) -> tuple[torch.Tensor, torch.Tensor]:
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            raise ValueError("Normalization requires training recordings")
        n_frames = self.lengths[indices].sum()
        mean = self.row_sum[indices].sum(0) / n_frames
        variance = self.row_sq[indices].sum(0) / n_frames - mean ** 2
        sd = np.sqrt(np.maximum(variance, 1e-12))
        return (torch.tensor(mean, dtype=torch.float32, device=self.device)[:, None],
                torch.tensor(sd, dtype=torch.float32, device=self.device)[:, None])

    def crop(self, index: int, start: int) -> torch.Tensor:
        if index in self.tiled:
            return self.tiled[index]
        offset = int(self.offsets[index]) + int(start)
        return self.data[:, offset:offset + WINDOW_FRAMES]

    def windows(self, index: int) -> list[int]:
        if index in self.tiled:
            return [0]
        return window_starts(int(self.lengths[index]))


def augment(x: torch.Tensor, lengths: torch.Tensor, generator: torch.Generator,
            config: TrainingConfig) -> torch.Tensor:
    """Apply one time mask and one frequency mask after standardization."""
    out = x.clone()
    for index in range(x.shape[0]):
        length = int(lengths[index])
        width = int(torch.randint(0, max(1, int(config.time_mask_fraction * length)) + 1,
                                  (1,), generator=generator))
        if width > 0 and length - width > 0:
            start = int(torch.randint(0, length - width + 1, (1,), generator=generator))
            out[index, :, start:start + width] = 0.0
        frequency_width = int(torch.randint(0, config.frequency_mask_max + 1,
                                            (1,), generator=generator))
        if frequency_width > 0:
            start = int(torch.randint(0, x.shape[1] - frequency_width + 1,
                                      (1,), generator=generator))
            out[index, start:start + frequency_width, :length] = 0.0
    return out


def make_batch(store: SpectrogramStore, indices, mean: torch.Tensor, sd: torch.Tensor,
               *, train: bool = False, generator: torch.Generator | None = None,
               starts=None, config: TrainingConfig | None = None):
    config = config or TrainingConfig()
    indices = [int(index) for index in indices]
    if starts is None:
        if generator is None:
            raise ValueError("Random training crops require a seeded generator")
        starts = [0 if i in store.tiled else int(torch.randint(
            0, int(store.lengths[i]) - WINDOW_FRAMES + 1, (1,), generator=generator))
                  for i in indices]
    if len(starts) != len(indices):
        raise ValueError("Each recording needs one window start")
    x = torch.stack([store.crop(i, start) for i, start in zip(indices, starts)])
    lengths = torch.full((len(indices),), WINDOW_FRAMES, dtype=torch.long, device=store.device)
    if train:
        if generator is None:
            raise ValueError("Training augmentation requires a seeded generator")
        gain = (torch.rand(len(indices), generator=generator) * 2 - 1) * config.gain_db
        x = x + (gain * math.log(10) / 10).to(store.device)[:, None, None]
    mask = (torch.arange(x.shape[2], device=store.device)[None, :] < lengths[:, None])[:, None, :]
    x = ((x - mean) / sd) * mask
    if train:
        x = augment(x, lengths, generator, config)
    return x[:, None], lengths


@torch.no_grad()
def predict_proba(model: nn.Module, store: SpectrogramStore, indices,
                  mean: torch.Tensor, sd: torch.Tensor,
                  config: TrainingConfig | None = None) -> np.ndarray:
    """Average window softmax probabilities separately for each recording."""
    config = config or TrainingConfig()
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return np.empty((0, len(CLASS_ORDER)), dtype=np.float64)
    model.eval()
    pairs = [(position, int(index), start)
             for position, index in enumerate(indices) for start in store.windows(int(index))]
    accumulated = np.zeros((len(indices), len(CLASS_ORDER)), dtype=np.float64)
    counts = np.zeros(len(indices), dtype=np.int64)
    for offset in range(0, len(pairs), config.inference_batch_size):
        chunk = pairs[offset:offset + config.inference_batch_size]
        x, lengths = make_batch(store, [p[1] for p in chunk], mean, sd,
                                starts=[p[2] for p in chunk], config=config)
        with torch.autocast(device_type=store.device.type, dtype=torch.float16,
                            enabled=config.mixed_precision and store.device.type == "cuda"):
            logits = model(x, lengths)
        probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()
        positions = np.array([p[0] for p in chunk])
        np.add.at(accumulated, positions, probabilities)
        np.add.at(counts, positions, 1)
    return accumulated / counts[:, None]


def fit_model(store: SpectrogramStore, labels, train_indices, *, epochs: int, seed: int,
              config: TrainingConfig | None = None, validation_indices=None, test_indices=None) -> dict:
    """Fit on one training partition with statistics estimated only on that partition."""
    config = config or TrainingConfig()
    labels = np.asarray(labels, dtype=np.int64)
    train_indices = np.asarray(train_indices, dtype=np.int64)
    counts = np.bincount(labels[train_indices], minlength=len(CLASS_ORDER)).astype(np.float64)
    if epochs < 1 or train_indices.size == 0 or np.any(counts == 0):
        raise ValueError("Training needs positive epochs and examples of every class")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    model = SwallowCNN().to(store.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler(store.device.type,
                                  enabled=config.mixed_precision and store.device.type == "cuda")
    weights = torch.tensor(len(train_indices) / (len(CLASS_ORDER) * counts),
                           dtype=torch.float32, device=store.device)
    mean, sd = store.norm_stats(train_indices)
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = rng.permutation(train_indices)
        loss_sum, n_batches = 0.0, 0
        for offset in range(0, len(permutation), config.batch_size):
            batch = permutation[offset:offset + config.batch_size]
            x, lengths = make_batch(store, batch, mean, sd, train=True,
                                    generator=generator, config=config)
            target = torch.as_tensor(labels[batch], device=store.device)
            with torch.autocast(device_type=store.device.type, dtype=torch.float16,
                                enabled=config.mixed_precision and store.device.type == "cuda"):
                logits = model(x, lengths)
            loss = F.cross_entropy(logits.float(), target, weight=weights)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
            n_batches += 1
        record = {"epoch": epoch, "train_loss": loss_sum / n_batches}
        if validation_indices is not None:
            probabilities = predict_proba(model, store, validation_indices, mean, sd, config)
            record["validation_macro_f1"] = float(f1_score(
                labels[validation_indices], probabilities.argmax(1), labels=[0, 1, 2],
                average="macro", zero_division=0))
        curve.append(record)
        LOGGER.info("Epoch %s/%s training loss %.6f%s", epoch, epochs, record["train_loss"],
                    " validation macro-F1 %.6f" % record["validation_macro_f1"]
                    if "validation_macro_f1" in record else "")
    result = {"model": model, "mean": mean, "sd": sd, "curve": curve,
              "class_weights": weights.detach().cpu().numpy()}
    if test_indices is not None:
        result["probabilities"] = predict_proba(model, store, test_indices, mean, sd, config)
    return result


@dataclass
class LoadedCheckpoint:
    model: SwallowCNN
    mean: torch.Tensor
    sd: torch.Tensor
    metadata: dict


def save_checkpoint(path: str | Path, result: dict, metadata: dict | None = None) -> None:
    """Write tensors and primitive metadata, without a pickled model instance."""
    metadata = json.loads(json.dumps(metadata or {}, allow_nan=False))
    payload = {
        "format": CHECKPOINT_FORMAT,
        "class_order": list(CLASS_ORDER),
        "state_dict": {name: value.detach().cpu() for name, value in result["model"].state_dict().items()},
        "mean": result["mean"].detach().cpu().reshape(64, 1),
        "sd": result["sd"].detach().cpu().reshape(64, 1),
        "metadata": metadata,
    }
    torch.save(payload, Path(path))


def load_checkpoint(path: str | Path, device: str = "cpu") -> LoadedCheckpoint:
    """Load the tensor checkpoint format using the restricted weights-only loader."""
    target = _device(device)
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Unrecognized fixed-window checkpoint")
    if payload.get("class_order") != list(CLASS_ORDER):
        raise ValueError("Checkpoint class order differs from the study labels")
    mean, sd = payload.get("mean"), payload.get("sd")
    if (not isinstance(mean, torch.Tensor) or not isinstance(sd, torch.Tensor)
            or mean.shape != (64, 1) or sd.shape != (64, 1)
            or not torch.isfinite(mean).all() or not torch.isfinite(sd).all()
            or torch.any(sd <= 0)):
        raise ValueError("Checkpoint normalization tensors are invalid")
    model = SwallowCNN()
    model.load_state_dict(payload["state_dict"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Checkpoint contains nonfinite model values")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint metadata must be a mapping")
    return LoadedCheckpoint(model.to(target).eval(), mean.to(target), sd.to(target), metadata)


def predict_recordings(checkpoint: str | Path | LoadedCheckpoint, waveforms,
                       *, device: str | None = None, batch_size: int = 512) -> np.ndarray:
    """Predict prepared waveforms with one model; no additional amplitude adjustment."""
    loaded = checkpoint if isinstance(checkpoint, LoadedCheckpoint) else load_checkpoint(
        checkpoint, device=device or "cpu")
    if device is not None and loaded.mean.device != _device(device):
        raise ValueError("Load the checkpoint on the requested device before prediction")
    store = SpectrogramStore(waveforms, loaded.mean.device)
    config = TrainingConfig(inference_batch_size=batch_size,
                            mixed_precision=loaded.metadata.get("mixed_precision", True))
    return predict_proba(loaded.model, store, np.arange(len(store.lengths)), loaded.mean, loaded.sd, config)


def _validate_dataset(dataset, config: TrainingConfig, *, require_training: bool = True):
    if getattr(dataset, "sample_rate", SAMPLE_RATE) != SAMPLE_RATE:
        raise ValueError("The fixed-window front end requires prepared 32 kHz waveforms")
    n = len(dataset.rows)
    labels = np.asarray(dataset.labels)
    groups = np.asarray(dataset.groups)
    folds = np.asarray(dataset.folds)
    if n == 0 or any(len(values) != n for values in (dataset.waveforms, labels, groups, folds)):
        raise ValueError("Dataset fields must be nonempty and have equal length")
    if labels.ndim != 1 or groups.ndim != 1 or folds.ndim != 1:
        raise ValueError("Labels, participant groups, and folds must be one-dimensional")
    if not set(labels.tolist()) <= set(CLASS_ORDER):
        raise ValueError("Dataset labels must be L, LD, or NoM")
    if require_training and set(labels.tolist()) != set(CLASS_ORDER):
        raise ValueError("The training dataset must contain all three instructed classes")
    if any(not str(group).strip() for group in groups):
        raise ValueError("Participant identifiers cannot be empty")
    if not np.issubdtype(folds.dtype, np.integer) or not set(folds.tolist()) <= set(range(1, 6)):
        raise ValueError("Outer folds must be integers numbered 1 through 5")
    for group in np.unique(groups):
        if len(np.unique(folds[groups == group])) != 1:
            raise ValueError("A participant occurs in multiple outer folds")
    if not set(config.folds) <= set(folds.tolist()):
        raise ValueError("A requested outer fold has no recordings")
    encoded = np.array([CLASS_ORDER.index(label) for label in labels], dtype=np.int64)
    for fold in config.folds if require_training else ():
        if len(np.unique(encoded[folds != fold])) != len(CLASS_ORDER):
            raise ValueError("Every outer-training partition must contain all classes")
    return encoded, groups, folds


def inner_partitions(labels, groups, folds, fold: int, config: TrainingConfig | None = None):
    """Return global row indices for each subject-disjoint inner training/validation split."""
    config = config or TrainingConfig()
    train = np.flatnonzero(np.asarray(folds) != fold)
    if len(np.unique(np.asarray(groups)[train])) < config.inner_splits:
        raise ValueError("Not enough outer-training participants for inner validation")
    splitter = StratifiedGroupKFold(n_splits=config.inner_splits, shuffle=True,
                                    random_state=config.split_seed + fold)
    partitions = []
    for inner_train, validation in splitter.split(np.zeros(len(train)), np.asarray(labels)[train],
                                                 np.asarray(groups)[train]):
        training_indices, validation_indices = train[inner_train], train[validation]
        if (not len(validation_indices) or len(np.unique(np.asarray(labels)[training_indices])) != 3):
            raise ValueError("Each inner training partition needs all classes and nonempty validation")
        if set(np.asarray(groups)[training_indices]) & set(np.asarray(groups)[validation_indices]):
            raise ValueError("Participant leakage in inner validation")
        partitions.append((training_indices, validation_indices))
    return partitions


def select_epochs(curves) -> tuple[list[int], int]:
    """Choose the earliest maximum per inner fold and round the median upward."""
    best = []
    for curve in curves:
        scores = np.asarray([row["validation_macro_f1"] for row in curve], dtype=float)
        if not scores.size or not np.isfinite(scores).all():
            raise ValueError("Epoch selection requires finite validation scores")
        best.append(int(np.argmax(scores)) + 1)
    if not best:
        raise ValueError("Epoch selection requires inner validation curves")
    return best, int(math.ceil(float(np.median(best))))


def _fingerprint(dataset) -> str:
    digest = hashlib.sha256()
    for row, waveform, label, group, fold in zip(
            dataset.rows, dataset.waveforms, dataset.labels, dataset.groups, dataset.folds):
        header = [str(row.get("recording_id", "")), str(label), str(group), int(fold)]
        digest.update(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        values = np.ascontiguousarray(validate_audio(waveform), dtype="<f4")
        digest.update(str(len(values)).encode("ascii"))
        digest.update(memoryview(values))
    return digest.hexdigest()


def _row_identities(dataset) -> list[str]:
    identities = []
    for row, label, group, fold in zip(dataset.rows, dataset.labels, dataset.groups, dataset.folds):
        recording_id = str(row.get("recording_id", "")).strip()
        if not recording_id:
            raise ValueError("A recording identifier is required to bind held-out predictions")
        header = [recording_id, str(label), str(group), int(fold)]
        identities.append(hashlib.sha256(json.dumps(header, separators=(",", ":")).encode("utf-8")).hexdigest())
    if len(set(identities)) != len(identities):
        raise ValueError("Recording identities must be unique")
    return identities


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_curves(path: Path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_training(dataset, output: str | Path, config: TrainingConfig | None = None,
                 *, fixed_epochs: dict[tuple[int, int], int] | None = None) -> dict:
    """Train outer-fold models and return seed-averaged out-of-fold probabilities.

    ``fixed_epochs[(seed, fold)]`` reuses clean selected epoch counts for matched
    robustness fits. It bypasses inner selection and is recorded as such. Outputs
    contain private predictions and checkpoints and must remain outside releases.
    """
    config = config or TrainingConfig()
    labels, groups, folds = _validate_dataset(dataset, config)
    partitions = {fold: inner_partitions(labels, groups, folds, fold, config)
                  for fold in config.folds} if fixed_epochs is None else {}
    if fixed_epochs is not None:
        for seed in config.seeds:
            for fold in config.folds:
                count = fixed_epochs.get((seed, fold))
                if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1:
                    raise ValueError("Fixed epoch counts are required for every seed and fold")
    target = _device(config.device)
    torch.backends.cudnn.benchmark = config.cudnn_benchmark
    store = SpectrogramStore(dataset.waveforms, target)
    fingerprint = _fingerprint(dataset)
    identities = np.asarray(_row_identities(dataset))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selected = np.flatnonzero(np.isin(folds, config.folds))
    per_seed = {seed: np.full((len(labels), 3), np.nan) for seed in config.seeds}
    settings = json.loads(json.dumps(asdict(config)))
    settings_path = output / "training_settings.json"
    if settings_path.exists():
        existing_settings = json.loads(settings_path.read_text(encoding="utf-8"))
        if (existing_settings.get("config") != settings
                or existing_settings.get("input_sha256") != fingerprint):
            raise ValueError("Existing training output was made with different data or settings")
    signatures = {(seed, fold): {"input_sha256": fingerprint, "config": settings,
                  "fixed_epochs": None if fixed_epochs is None else int(fixed_epochs[(seed, fold)])}
                  for seed in config.seeds for fold in config.folds}
    for seed in config.seeds:
        for fold in config.folds:
            existing = output / f"fixed_window_seed{seed}_fold{fold}.json"
            if existing.exists():
                if not config.resume:
                    raise FileExistsError("Training output exists; choose a fresh output directory")
                if json.loads(existing.read_text(encoding="utf-8")).get("signature") != signatures[(seed, fold)]:
                    raise ValueError("Existing training output was made with different data or settings")
    settings_path.write_text(
        json.dumps({"config": settings, "input_sha256": fingerprint,
                    "torch": str(torch.__version__), "device": str(target)}, indent=2) + "\n",
        encoding="utf-8")
    runs, checkpoint_paths = [], []
    for seed in config.seeds:
        for fold in config.folds:
            tag = f"fixed_window_seed{seed}_fold{fold}"
            checkpoint_path = output / f"{tag}.pt"
            run_path = output / f"{tag}.json"
            probabilities_path = output / f"{tag}_probabilities.npz"
            train = np.flatnonzero(folds != fold)
            test = np.flatnonzero(folds == fold)
            signature = signatures[(seed, fold)]
            if config.resume and run_path.exists():
                record = json.loads(run_path.read_text(encoding="utf-8"))
                if record.get("signature") != signature:
                    raise ValueError("Existing training output was made with different data or settings")
                if (record.get("checkpoint_sha256") != _file_digest(checkpoint_path)
                        or record.get("probabilities_sha256") != _file_digest(probabilities_path)):
                    raise ValueError("Completed training artifacts have changed; use a fresh output directory")
                loaded = load_checkpoint(checkpoint_path)
                expected = {"seed": seed, "fold": fold, "input_sha256": fingerprint,
                            "final_epochs": record["final_epochs"],
                            "held_out_rows_sha256": identities[test].tolist()}
                if any(loaded.metadata.get(key) != value for key, value in expected.items()):
                    raise ValueError("Checkpoint provenance differs from completed training metadata")
                with np.load(probabilities_path, allow_pickle=False) as saved:
                    if not np.array_equal(saved["indices"], test):
                        raise ValueError("Saved predictions do not match outer-test rows")
                    probabilities = saved["probabilities"]
                if (probabilities.shape != (len(test), 3) or not np.isfinite(probabilities).all()
                        or np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1)):
                    raise ValueError("Saved outer-test probabilities are invalid")
                LOGGER.info("Reusing completed seed %s outer fold %s", seed, fold)
            else:
                if run_path.exists() and not config.resume:
                    raise FileExistsError("Training output exists; choose a fresh output directory")
                started = time.monotonic()
                curves = []
                if fixed_epochs is None:
                    for inner_fold, (inner_train, validation) in enumerate(partitions[fold]):
                        result = fit_model(store, labels, inner_train, epochs=config.max_epochs,
                                           seed=seed * 100000 + fold * 100 + inner_fold,
                                           config=config, validation_indices=validation)
                        curves.append(result["curve"])
                        _write_curves(output / f"{tag}_inner_curves.csv", [
                            {"inner_fold": k + 1, **row} for k, curve in enumerate(curves) for row in curve])
                        LOGGER.info("Seed %s outer fold %s inner fold %s complete", seed, fold, inner_fold + 1)
                    best_epochs, final_epochs = select_epochs(curves)
                else:
                    best_epochs, final_epochs = [], int(fixed_epochs[(seed, fold)])
                result = fit_model(store, labels, train, epochs=final_epochs,
                                   seed=seed * 100000 + fold * 100 + 99,
                                   config=config, test_indices=test)
                probabilities = result["probabilities"]
                record = {"seed": seed, "fold": fold, "inner_best_epochs": best_epochs,
                          "final_epochs": final_epochs, "n_train": len(train), "n_test": len(test),
                          "outer_test_macro_f1": float(f1_score(labels[test], probabilities.argmax(1),
                                                                 average="macro")),
                          "epoch_selection": "inner-validation" if fixed_epochs is None else "fixed-from-clean",
                          "checkpoint": checkpoint_path.name,
                          "seconds": time.monotonic() - started, "signature": signature}
                save_checkpoint(checkpoint_path, result, {"seed": seed, "fold": fold,
                                "final_epochs": final_epochs, "mixed_precision": config.mixed_precision,
                                "input_sha256": fingerprint, "class_weights": result["class_weights"].tolist(),
                                "held_out_rows_sha256": identities[test].tolist()})
                np.savez_compressed(probabilities_path, indices=test, probabilities=probabilities)
                record["checkpoint_sha256"] = _file_digest(checkpoint_path)
                record["probabilities_sha256"] = _file_digest(probabilities_path)
                _write_curves(output / f"{tag}_inner_curves.csv", [
                    {"inner_fold": k + 1, **row} for k, curve in enumerate(curves) for row in curve])
                _write_curves(output / f"{tag}_final_curve.csv", result["curve"])
                run_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                LOGGER.info("Seed %s outer fold %s: %s final epochs complete", seed, fold, final_epochs)
            per_seed[seed][test] = probabilities
            runs.append(record)
            checkpoint_paths.append(checkpoint_path)
    subset_probabilities = {seed: probabilities[selected] for seed, probabilities in per_seed.items()}
    probabilities = np.mean(np.stack(list(subset_probabilities.values())), axis=0)
    summary = {"config": settings, "input_sha256": fingerprint, "selected_recordings": len(selected),
               "class_order": list(CLASS_ORDER), "runs": runs}
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
    return {"selected_indices": selected, "probabilities": probabilities,
            "per_seed_probabilities": subset_probabilities, "runs": runs,
            "checkpoint_paths": checkpoint_paths, "metadata": summary}


def predict_oof(dataset, checkpoint_paths, *, device: str = "cpu", batch_size: int = 512) -> dict:
    """Apply each fold model only to its held-out recordings, then average seeds."""
    if isinstance(checkpoint_paths, (str, Path)):
        directory = Path(checkpoint_paths)
        summary = json.loads((directory / "training_summary.json").read_text(encoding="utf-8"))
        checkpoint_paths = []
        for run in summary["runs"]:
            relative = Path(run["checkpoint"])
            if relative.is_absolute() or relative.name != str(relative):
                raise ValueError("Checkpoint entries must be filenames within the training directory")
            checkpoint_paths.append(directory / relative)
    by_fold = {}
    for path in checkpoint_paths:
        loaded = load_checkpoint(path, device)
        fold, seed = loaded.metadata.get("fold"), loaded.metadata.get("seed")
        if not isinstance(fold, int) or fold not in range(1, 6) or not isinstance(seed, int):
            raise ValueError("Out-of-fold prediction needs checkpoints with seed and fold metadata")
        if seed in by_fold.setdefault(fold, {}):
            raise ValueError("Duplicate model for a seed and outer fold")
        by_fold[fold][seed] = loaded
    if not by_fold:
        raise ValueError("At least one checkpoint is required")
    expected_seeds = set(next(iter(by_fold.values())))
    if any(set(models) != expected_seeds for models in by_fold.values()):
        raise ValueError("Every selected outer fold must have the same model seeds")
    config = TrainingConfig(seeds=tuple(sorted(expected_seeds)), folds=tuple(sorted(by_fold)))
    _, _, folds = _validate_dataset(dataset, config, require_training=False)
    identities = np.asarray(_row_identities(dataset))
    selected = np.flatnonzero(np.isin(folds, config.folds))
    positions = {int(index): position for position, index in enumerate(selected)}
    probabilities = np.empty((len(selected), 3), dtype=np.float64)
    for fold, models in by_fold.items():
        indices = np.flatnonzero(folds == fold)
        for loaded in models.values():
            authorized = loaded.metadata.get("held_out_rows_sha256")
            if not isinstance(authorized, list) or not set(identities[indices]) <= set(authorized):
                raise ValueError("Dataset rows are not the checkpoint's held-out recordings")
        waveforms = [dataset.waveforms[index] for index in indices]
        predictions = [predict_recordings(model, waveforms, batch_size=batch_size)
                       for model in models.values()]
        probabilities[[positions[int(i)] for i in indices]] = np.mean(predictions, axis=0)
    return {"selected_indices": selected, "probabilities": probabilities}
