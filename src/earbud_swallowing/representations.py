"""Recording and window representations used by the comparison models."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.fft import dct

from .audio import SAMPLE_RATE, loop_tile, validate_audio
from .features import HOP_SAMPLES, WINDOW_FRAMES, handcrafted_features, logmel, window_starts

HANDCRAFTED_NAMES = (
    "duration", "snr_db", "spectral_centroid", "spectral_bandwidth",
    "spectral_rolloff", "zero_crossing_rate", "peak_frequency", "rms_energy",
    "crest_factor", "silence_percentage",
)
WINDOW_HANDCRAFTED_NAMES = HANDCRAFTED_NAMES[1:]
REPRESENTATIONS = (
    "handcrafted", "duration", "without_duration", "without_duration_silence",
    "mfcc_recording", "logmel_recording", "egemaps_recording",
    "mfcc_window", "logmel_window", "handcrafted_window", "egemaps_window",
)


@dataclass
class FeatureMatrix:
    """Feature rows and their recording positions, with optional extraction provenance."""

    values: np.ndarray
    recording_indices: np.ndarray
    names: tuple[str, ...]
    representation: str
    unit: str
    provenance: dict = field(default_factory=dict)
    recording_ids: tuple[str, ...] = ()

    def validate(self, n_recordings: int) -> "FeatureMatrix":
        self.values = np.asarray(self.values, dtype=np.float64)
        positions = np.asarray(self.recording_indices)
        if self.values.ndim != 2 or not all(self.values.shape):
            raise ValueError("Features must be a nonempty two-dimensional matrix")
        if not np.isfinite(self.values).all():
            raise ValueError("Features contain nonfinite values")
        if positions.ndim != 1 or len(positions) != len(self.values) or positions.dtype.kind not in "iu":
            raise ValueError("Each feature row needs an integer recording position")
        if n_recordings < 1 or np.any(positions < 0) or np.any(positions >= n_recordings):
            raise ValueError("Feature recording positions lie outside the manifest")
        self.recording_indices = positions.astype(np.int64)
        counts = np.bincount(self.recording_indices, minlength=n_recordings)
        if np.any(counts == 0):
            raise ValueError("Every manifest recording must have at least one feature row")
        if self.unit not in {"recording", "window"}:
            raise ValueError("Feature unit must be recording or window")
        if self.unit == "recording" and np.any(counts != 1):
            raise ValueError("A recording representation must have exactly one row per recording")
        if len(self.names) != self.values.shape[1] or len(set(self.names)) != len(self.names):
            raise ValueError("Feature names must be unique and align with matrix columns")
        if any(not isinstance(name, str) or not name.strip() for name in self.names):
            raise ValueError("Feature names must be nonempty text")
        if self.recording_ids and (len(self.recording_ids) != n_recordings or len(set(self.recording_ids)) != n_recordings):
            raise ValueError("Feature recording identifiers must be unique and cover the manifest")
        return self

    def validate_for(self, dataset) -> "FeatureMatrix":
        self.validate(len(dataset.rows))
        ids = tuple(str(row["recording_id"]) for row in dataset.rows)
        if self.recording_ids and self.recording_ids != ids:
            raise ValueError("Feature recording identifiers do not match manifest order")
        if not self.recording_ids:
            self.recording_ids = ids
        return self


def mfcc_names() -> tuple[str, ...]:
    return tuple(
        [f"mfcc_c{i}_mean" for i in range(20)] + [f"mfcc_c{i}_sd" for i in range(20)]
        + [f"mfcc_d{i}_mean" for i in range(20)] + [f"mfcc_d{i}_sd" for i in range(20)]
    )


def mfcc_stats(spectrogram: np.ndarray) -> np.ndarray:
    """Twenty DCT-II coefficients and regression deltas, each with mean and SD."""
    values = np.asarray(spectrogram, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 64 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("MFCC statistics require a finite (64, frames) log-mel matrix")
    coefficients = dct(values, type=2, norm="ortho", axis=0)[:20]
    count = coefficients.shape[1]
    padded = np.pad(coefficients, ((0, 0), (4, 4)), mode="edge")
    delta = sum(
        lag * (padded[:, 4 + lag:4 + lag + count] - padded[:, 4 - lag:4 - lag + count])
        for lag in range(1, 5)
    ) / 60.0
    return np.concatenate([coefficients.mean(1), coefficients.std(1), delta.mean(1), delta.std(1)])


def logmel_stats(spectrogram: np.ndarray) -> np.ndarray:
    values = np.asarray(spectrogram, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 64 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("Log-mel statistics require a finite (64, frames) matrix")
    return np.concatenate([values.mean(1), values.std(1)])


def logmel_names() -> tuple[str, ...]:
    return tuple([f"lmel_b{i}_mean" for i in range(64)] + [f"lmel_b{i}_sd" for i in range(64)])


def audio_windows(audio: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Use the fixed-window frame grid; the final waveform slice may be shorter."""
    values = validate_audio(audio)
    samples = 4 * SAMPLE_RATE
    if len(values) < samples:
        return [(0, loop_tile(values, samples))]
    return [(start, values[start * HOP_SAMPLES:start * HOP_SAMPLES + samples])
            for start in window_starts(1 + len(values) // HOP_SAMPLES)]


def window_snr_db(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Energy ratio of the loudest and quietest ten percent of short frames."""
    values = validate_audio(audio)
    frame = int(0.02 * sample_rate)
    hop = frame // 2
    if frame < 2 or hop < 1:
        raise ValueError("Sampling rate is too small for the frame energy calculation")
    starts = np.arange(0, max(1, len(values) - frame), hop)
    energies = np.sort([np.mean(values[start:start + frame].astype(np.float64) ** 2) for start in starts])
    count = max(1, int(0.1 * len(energies)))
    return float(10 * np.log10((np.mean(energies[-count:]) + 1e-12) / (np.mean(energies[:count]) + 1e-12)))


def window_handcrafted(audio: np.ndarray) -> np.ndarray:
    values = validate_audio(audio)
    features = handcrafted_features(values)
    features["snr_db"] = window_snr_db(values)
    return np.asarray([features[name] for name in WINDOW_HANDCRAFTED_NAMES], dtype=np.float64)


def _egemaps_extractor():
    try:
        import opensmile
    except ImportError as exc:
        raise ImportError("Install the optional opensmile dependency to extract eGeMAPSv02") from exc
    return opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                           feature_level=opensmile.FeatureLevel.Functionals)


def extract_feature_matrix(dataset, representation: str, *, waveforms=None,
                           sample_rate: int | None = None) -> FeatureMatrix:
    """Extract a comparison representation from already prepared recording audio.

    NoM audio must already use its protocol window at the supplied sampling rate.
    Sampling-rate overrides are supported for scalar whole-recording features;
    spectral-window representations use the native front end.
    """
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}")
    if sample_rate is None:
        sample_rate = getattr(dataset, "sample_rate", SAMPLE_RATE)
    audio = dataset.waveforms if waveforms is None else waveforms
    if len(audio) != len(dataset.rows):
        raise ValueError("Waveforms must align with the manifest")
    scalar = representation in {"handcrafted", "duration", "without_duration", "without_duration_silence"}
    if sample_rate != SAMPLE_RATE and not scalar:
        raise ValueError("Spectral and window representations require native-rate input")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("Sampling rate must be a positive integer")
    sample_rate = int(sample_rate)
    unit = "window" if representation.endswith("_window") else "recording"
    extractor = _egemaps_extractor() if representation.startswith("egemaps") else None
    rows, positions = [], []
    names: tuple[str, ...] = ()
    for index, (row, waveform) in enumerate(zip(dataset.rows, audio)):
        values = validate_audio(waveform)
        if scalar:
            features = handcrafted_features(values, sample_rate, no_movement=row["label"] == "NoM")
            names = HANDCRAFTED_NAMES
            if representation == "duration":
                names = ("duration",)
            elif representation == "without_duration":
                names = HANDCRAFTED_NAMES[1:]
            elif representation == "without_duration_silence":
                names = tuple(name for name in HANDCRAFTED_NAMES if name not in {"duration", "silence_percentage"})
            rows.append([features[name] for name in names]); positions.append(index)
            continue
        if representation.startswith("mfcc") or representation.startswith("logmel"):
            spectrum = logmel(values)
            if unit == "recording":
                segments = [spectrum]
            elif len(values) < 4 * SAMPLE_RATE:
                segments = [logmel(loop_tile(values, 4 * SAMPLE_RATE))[:, :WINDOW_FRAMES]]
            else:
                segments = [spectrum[:, start:start + WINDOW_FRAMES] for start in window_starts(spectrum.shape[1])]
            names = mfcc_names() if representation.startswith("mfcc") else logmel_names()
            for segment in segments:
                rows.append(mfcc_stats(segment) if representation.startswith("mfcc") else logmel_stats(segment))
                positions.append(index)
        else:
            segments = [values] if unit == "recording" else [segment for _, segment in audio_windows(values)]
            for segment in segments:
                if representation == "handcrafted_window":
                    names = WINDOW_HANDCRAFTED_NAMES
                    vector = window_handcrafted(segment)
                else:
                    output = extractor.process_signal(np.asarray(segment, dtype=np.float32), sample_rate).iloc[0]
                    current_names = tuple(f"egemaps_{name}" for name in output.index)
                    if names and current_names != names:
                        raise ValueError("eGeMAPS columns changed between recordings")
                    names = current_names
                    vector = output.to_numpy(dtype=np.float64)
                    if unit == "window" and not np.any(segment):
                        vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
                rows.append(vector); positions.append(index)
    provenance = {"sample_rate_hz": sample_rate}
    if representation.startswith("egemaps"):
        provenance.update(feature_set="eGeMAPSv02", feature_level="Functionals", opensmile_version=version("opensmile"))
    matrix = FeatureMatrix(np.asarray(rows, dtype=np.float64), np.asarray(positions, dtype=np.int64), names,
                           representation, unit, provenance,
                           tuple(str(row["recording_id"]) for row in dataset.rows))
    return matrix.validate_for(dataset)


def save_feature_matrix(matrix: FeatureMatrix, path: str | Path) -> None:
    """Write local features with non-object arrays, including recording identities."""
    if not matrix.recording_ids:
        raise ValueError("Saving features requires the ordered recording identifiers")
    matrix.validate(len(matrix.recording_ids))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        np.savez_compressed(handle, values=matrix.values, recording_indices=matrix.recording_indices,
                            feature_names=np.asarray(matrix.names), recording_ids=np.asarray(matrix.recording_ids),
                            representation=np.asarray(matrix.representation), unit=np.asarray(matrix.unit),
                            provenance=np.asarray(json.dumps(matrix.provenance, sort_keys=True)))


def load_feature_matrix(path: str | Path, dataset) -> FeatureMatrix:
    """Load local features and realign recording identities to the manifest."""
    with np.load(path, allow_pickle=False) as archive:
        required = {"values", "recording_indices", "feature_names", "recording_ids", "representation", "unit", "provenance"}
        if set(archive.files) != required:
            raise ValueError("Feature archive fields do not match the documented format")
        old_ids = tuple(str(value) for value in archive["recording_ids"].tolist())
        matrix = FeatureMatrix(archive["values"].copy(), archive["recording_indices"].copy(),
                               tuple(str(value) for value in archive["feature_names"].tolist()),
                               str(archive["representation"].item()), str(archive["unit"].item()),
                               json.loads(str(archive["provenance"].item())), old_ids)
    matrix.validate(len(old_ids))
    new_ids = tuple(str(row["recording_id"]) for row in dataset.rows)
    if len(set(new_ids)) != len(new_ids) or set(old_ids) != set(new_ids):
        raise ValueError("Feature archive and manifest must contain the same unique recording identifiers")
    remap = np.asarray([new_ids.index(value) for value in old_ids], dtype=np.int64)
    matrix.recording_indices = remap[matrix.recording_indices]
    matrix.recording_ids = new_ids
    return matrix.validate_for(dataset)


def pool_embedding_statistics(matrix: FeatureMatrix) -> FeatureMatrix:
    """Pool window embeddings into recording means and population SDs."""
    if matrix.unit != "window" or not matrix.recording_ids:
        raise ValueError("Pooling requires window features with recording identities")
    count = len(matrix.recording_ids)
    matrix.validate(count)
    positions = matrix.recording_indices
    counts = np.bincount(positions, minlength=count)
    mean = np.zeros((count, matrix.values.shape[1]), dtype=np.float64)
    np.add.at(mean, positions, matrix.values)
    mean /= counts[:, None]
    variance = np.zeros_like(mean)
    np.add.at(variance, positions, (matrix.values - mean[positions]) ** 2)
    variance /= counts[:, None]
    names = tuple([name + "_mean" for name in matrix.names] + [name + "_sd" for name in matrix.names])
    representation = matrix.representation.removesuffix("_window") + "_recording"
    return FeatureMatrix(np.hstack([mean, np.sqrt(variance)]), np.arange(count), names,
                         representation, "recording", {**matrix.provenance, "pooling": "mean_and_population_sd"},
                         matrix.recording_ids).validate(count)
