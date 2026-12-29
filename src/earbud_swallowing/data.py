"""Load authorized prepared audio while retaining participant and fold alignment."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from .audio import SAMPLE_RATE, load_wav, rest_window, validate_audio
from .validation import load_manifest, resolve_audio_path, validate_manifest_rows


@dataclass(frozen=True)
class RecordingDataset:
    """Aligned recording metadata, analyzed segments and original waveforms.

    ``waveforms`` contains the 15-second NoM window and full active recordings.
    ``raw_waveforms`` retains the prepared files before NoM windowing, which is
    needed when resampling precedes that operation. Subsetting preserves the
    original perturbation indices rather than renumbering retained recordings.
    """

    rows: list[dict]
    waveforms: list[np.ndarray]
    raw_waveforms: list[np.ndarray] | None = None
    sample_rate: int = SAMPLE_RATE
    randomization_indices: np.ndarray | None = None
    reference_durations_seconds: np.ndarray | None = None
    duration_control_bounds: tuple[float, float] | None = None

    def __post_init__(self):
        normalized = validate_manifest_rows(self.rows)
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, (int, np.integer)) or self.sample_rate < 1:
            raise ValueError("sample_rate must be a positive integer")
        if len(normalized) != len(self.waveforms):
            raise ValueError("Waveforms must align with manifest rows")
        audio = [validate_audio(value) for value in self.waveforms]
        original = audio if self.raw_waveforms is None else [validate_audio(value) for value in self.raw_waveforms]
        if len(original) != len(normalized):
            raise ValueError("Original waveforms must align with manifest rows")
        indices = self.randomization_indices
        if indices is None:
            indices = np.asarray([row.get("randomization_index", i) for i, row in enumerate(normalized)], dtype=np.int64)
        else:
            indices = np.asarray(indices)
            if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError("Randomization indices must be a one-dimensional integer array")
            indices = indices.astype(np.int64, copy=True)
        if len(indices) != len(normalized) or np.any(indices < 0) or len(np.unique(indices)) != len(indices):
            raise ValueError("Randomization indices must be unique nonnegative integers aligned with recordings")
        if any("randomization_index" in row and row["randomization_index"] != int(index)
               for row, index in zip(normalized, indices)):
            raise ValueError("Randomization indices disagree with the manifest")
        object.__setattr__(self, "rows", normalized)
        object.__setattr__(self, "waveforms", audio)
        object.__setattr__(self, "raw_waveforms", original)
        object.__setattr__(self, "randomization_indices", indices)
        durations = (np.asarray([len(value) / self.sample_rate for value in audio])
                     if self.reference_durations_seconds is None else
                     np.asarray(self.reference_durations_seconds, dtype=np.float64).copy())
        if durations.shape != (len(normalized),) or not np.isfinite(durations).all() or np.any(durations <= 0):
            raise ValueError("Reference durations must be positive finite values aligned with recordings")
        bounds = self.duration_control_bounds
        if bounds is None:
            by_class = [durations[self.labels == label] for label in ("L", "LD")]
            if all(len(values) for values in by_class):
                bounds = (max(float(np.percentile(values, 5)) for values in by_class),
                          min(float(np.percentile(values, 95)) for values in by_class))
        elif len(bounds) != 2 or not np.isfinite(bounds).all():
            raise ValueError("Duration control bounds must contain two finite values")
        object.__setattr__(self, "reference_durations_seconds", durations)
        object.__setattr__(self, "duration_control_bounds", None if bounds is None else tuple(bounds))

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([row["label"] for row in self.rows])

    @property
    def groups(self) -> np.ndarray:
        return np.asarray([row["participant_id"] for row in self.rows])

    @property
    def folds(self) -> np.ndarray:
        return np.asarray([row["outer_fold"] for row in self.rows], dtype=np.int64)

    @property
    def recording_ids(self) -> np.ndarray:
        return np.asarray([row["recording_id"] for row in self.rows])

    def subset(self, indices: Sequence[int] | np.ndarray) -> RecordingDataset:
        selected = np.asarray(indices)
        if selected.dtype == bool:
            if selected.shape != (len(self),):
                raise ValueError("Boolean selection must have one value per recording")
            selected = np.flatnonzero(selected)
        if selected.ndim != 1 or not np.issubdtype(selected.dtype, np.integer):
            raise ValueError("Selection must contain integer row positions")
        if len(selected) == 0 or np.any(selected < 0) or np.any(selected >= len(self)):
            raise ValueError("Selection must identify existing recordings")
        if len(np.unique(selected)) != len(selected):
            raise ValueError("A recording cannot be selected twice")
        return RecordingDataset(
            [self.rows[i] for i in selected], [self.waveforms[i] for i in selected],
            [self.raw_waveforms[i] for i in selected], self.sample_rate,
            self.randomization_indices[selected],
            self.reference_durations_seconds[selected], self.duration_control_bounds,
        )

    def with_waveforms(
        self, waveforms: Sequence[np.ndarray], *,
        raw_waveforms: Sequence[np.ndarray] | None = None, sample_rate: int | None = None,
    ) -> RecordingDataset:
        """Return transformed analyzed segments with unchanged row identities."""
        return replace(
            self, waveforms=list(waveforms),
            raw_waveforms=self.raw_waveforms if raw_waveforms is None else list(raw_waveforms),
            sample_rate=self.sample_rate if sample_rate is None else sample_rate,
        )


def load_dataset(manifest: str | Path, data_root: str | Path | None = None) -> RecordingDataset:
    """Read prepared mono PCM files and apply the supervised NoM window once.

    The manifest order is preserved. No peak normalization, task relabeling,
    clinical exclusion or fold generation is performed by this loader.
    """
    if data_root is None:
        data_root = Path(manifest).resolve().parent
    rows = load_manifest(manifest, data_root=data_root, require_files=True)
    raw = [load_wav(resolve_audio_path(str(row["audio_path"]), data_root))[0] for row in rows]
    segments = [rest_window(audio) if row["label"] == "NoM" else audio for row, audio in zip(rows, raw)]
    return RecordingDataset(rows, segments, raw)
