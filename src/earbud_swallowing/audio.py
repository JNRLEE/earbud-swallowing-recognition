"""Audio input and recording-window preparation."""

from __future__ import annotations

from pathlib import Path
import wave

import numpy as np

SAMPLE_RATE = 32000


def validate_audio(audio: np.ndarray) -> np.ndarray:
    """Require a nonempty finite mono waveform without changing its amplitude."""
    values = np.asarray(audio, dtype=np.float32)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Audio must be a nonempty one-dimensional waveform")
    if not np.isfinite(values).all():
        raise ValueError("Audio contains nonfinite samples")
    return values


def load_wav(path: str | Path, expected_sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Read mono 16-bit PCM samples as float32 divided by 32768.

    Files must already have the required sampling rate. No resampling, gain
    adjustment, channel selection, or manual editing is performed here.
    """
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError("Expected mono 16-bit PCM WAV audio")
        if handle.getcomptype() != "NONE":
            raise ValueError("Compressed WAV audio is not supported")
        sample_rate = handle.getframerate()
        if sample_rate != expected_sample_rate:
            raise ValueError(f"Expected {expected_sample_rate} Hz audio; received {sample_rate} Hz")
        count = handle.getnframes()
        frames = handle.readframes(count)
    if len(frames) != count * 2:
        raise ValueError("WAV sample data are truncated")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return validate_audio(audio), sample_rate


def rest_window(audio: np.ndarray, sample_rate: int = SAMPLE_RATE, seconds: float = 15.0) -> np.ndarray:
    """Center-crop or symmetrically zero-pad the instructed NoM recording.

    This operation represents the supervised recording protocol. It is not an
    event detector and must not be applied to arbitrary quiet periods at home.
    """
    values = validate_audio(audio)
    if sample_rate <= 0 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Sampling rate and window duration must be positive")
    target = int(round(seconds * sample_rate))
    if target < 1:
        raise ValueError("The requested window contains no samples")
    if len(values) >= target:
        start = (len(values) - target) // 2
        return values[start:start + target]
    total = target - len(values)
    left = total // 2
    return np.pad(values, (left, total - left), mode="constant")


def loop_tile(audio: np.ndarray, n_samples: int) -> np.ndarray:
    """Repeat a short waveform and take exactly the requested sample count."""
    values = validate_audio(audio)
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("The requested sample count must be a positive integer")
    return np.tile(values, int(np.ceil(n_samples / len(values))))[:n_samples]
