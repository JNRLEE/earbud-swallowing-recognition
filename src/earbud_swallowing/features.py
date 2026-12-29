"""Log-mel windows and interpretable whole-recording acoustic features."""

from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE, loop_tile, validate_audio

FFT_SIZE = 1024
HOP_SAMPLES = 320
MEL_BANDS = 64
MIN_FREQUENCY = 20.0
LOG_EPSILON = 1e-6
WINDOW_FRAMES = 400
WINDOW_HOP_FRAMES = 100
WINDOW_SECONDS = 4.0
CLASS_ORDER = ("L", "LD", "NoM")
FEATURE_NAMES = (
    "duration", "silence_percentage", "zero_crossing_rate", "snr_db",
    "crest_factor", "spectral_rolloff", "spectral_centroid", "rms_energy",
    "spectral_bandwidth", "peak_frequency",
)


def hz_to_mel(frequency):
    return 2595.0 * np.log10(1.0 + np.asarray(frequency, dtype=np.float64) / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    fft_size: int = FFT_SIZE,
    n_mels: int = MEL_BANDS,
    fmin: float = MIN_FREQUENCY,
    fmax: float | None = None,
) -> np.ndarray:
    """HTK triangular filters without area normalization, in float32."""
    if fmax is None:
        fmax = sample_rate / 2.0
    if sample_rate <= 0 or fft_size < 2 or n_mels < 1:
        raise ValueError("Invalid filterbank dimensions")
    if not 0 <= fmin < fmax <= sample_rate / 2.0:
        raise ValueError("Filterbank frequencies must lie within the Nyquist range")
    frequencies = np.linspace(0.0, sample_rate / 2.0, fft_size // 2 + 1)
    points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(points)
    bank = np.zeros((n_mels, len(frequencies)), dtype=np.float64)
    for band in range(n_mels):
        low, center, high = hz_points[band:band + 3]
        rise = (frequencies - low) / (center - low)
        fall = (high - frequencies) / (high - center)
        bank[band] = np.maximum(0.0, np.minimum(rise, fall))
    return bank.astype(np.float32)


MEL_FILTERBANK = mel_filterbank()
PERIODIC_HANN = (
    0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FFT_SIZE) / FFT_SIZE)
).astype(np.float32)


def logmel(audio: np.ndarray) -> np.ndarray:
    """Return centered log-mel power, shaped (64, 1 + samples // 320).

    Per-band training-set standardization is a separate operation. No statistics
    are estimated from the input recording by this function.
    """
    values = validate_audio(audio)
    pad = FFT_SIZE // 2
    padded = np.pad(values, (pad, pad), mode="reflect")
    count = 1 + (len(padded) - FFT_SIZE) // HOP_SAMPLES
    indices = np.arange(FFT_SIZE)[None, :] + HOP_SAMPLES * np.arange(count)[:, None]
    frames = padded[indices] * PERIODIC_HANN[None, :]
    spectrum = np.fft.rfft(frames, axis=1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)
    mel_power = MEL_FILTERBANK @ power.T
    return np.log(mel_power + LOG_EPSILON).astype(np.float32)


def window_starts(
    n_frames: int,
    window_frames: int = WINDOW_FRAMES,
    hop_frames: int = WINDOW_HOP_FRAMES,
) -> list[int]:
    """Sliding frame offsets, including a final window aligned to the end."""
    if window_frames < 1 or hop_frames < 1 or n_frames < window_frames:
        raise ValueError("The spectrogram must contain at least one complete window")
    starts = list(range(0, n_frames - window_frames + 1, hop_frames))
    if starts[-1] + window_frames < n_frames:
        starts.append(n_frames - window_frames)
    return starts


def windowed_logmel(audio: np.ndarray) -> np.ndarray:
    """Create (windows, 64, 400) inputs with the study's window convention.

    Waveforms shorter than four seconds are loop-tiled before feature extraction
    and contribute one input. Longer inputs include the centered final STFT frame;
    end alignment therefore follows frame count rather than rounded seconds.
    """
    values = validate_audio(audio)
    target_samples = int(round(WINDOW_SECONDS * SAMPLE_RATE))
    if len(values) < target_samples:
        return logmel(loop_tile(values, target_samples))[:, :WINDOW_FRAMES][None, :, :]
    spectrogram = logmel(values)
    return np.stack([
        spectrogram[:, start:start + WINDOW_FRAMES]
        for start in window_starts(spectrogram.shape[1])
    ])


def handcrafted_features(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    no_movement: bool = False,
) -> dict[str, float]:
    """Extract the ten scalar features in their fixed reporting order.

    For protocol-standardized NoM audio, use ``no_movement=True`` after
    ``rest_window``. Its silent-frame endpoint and finite-power SNR conventions
    differ from those used for the original active-task whole recordings.
    """
    values = validate_audio(audio)
    if sample_rate <= 0:
        raise ValueError("Sampling rate must be positive")
    duration = len(values) / sample_rate
    if no_movement and len(values) != int(round(15.0 * sample_rate)):
        raise ValueError("NoM features require the protocol-standardized 15-second window")
    spectrum = np.fft.rfft(values)
    magnitude = np.abs(spectrum)
    power = magnitude ** 2
    frequencies = np.fft.rfftfreq(len(values), 1.0 / sample_rate)
    total_power = float(power.sum())
    if total_power > 0:
        centroid = float(np.sum(frequencies * power) / total_power)
        bandwidth = float(np.sqrt(np.sum((frequencies - centroid) ** 2 * power) / total_power))
        indices = np.where(np.cumsum(power) >= 0.85 * np.cumsum(power)[-1])[0]
        rolloff = float(frequencies[indices[0]]) if len(indices) else float(frequencies[-1])
        peak_frequency = float(frequencies[np.argmax(magnitude)])
    else:
        centroid = bandwidth = rolloff = peak_frequency = 0.0
    crossings = np.sum(np.abs(np.diff(np.sign(values)))) / 2.0
    rms = np.sqrt(np.mean(values ** 2))
    peak = np.max(np.abs(values))
    if no_movement:
        crest_factor = float(float(peak) / float(rms)) if rms > 0 else 0.0
    else:
        crest_factor = float(peak / rms) if rms > 0 else 0.0
    noise_samples = max(1, int(2.0 * sample_rate))
    if len(values) > 2 * noise_samples:
        noise = np.concatenate([values[:noise_samples], values[-noise_samples:]])
        central = values[noise_samples:-noise_samples]
    else:
        quarter = max(1, len(values) // 4)
        noise = np.concatenate([values[:quarter], values[-quarter:]])
        central = values[quarter:-quarter] if len(values) > 2 * quarter else values
    if no_movement:
        noise_power = float(np.mean(noise ** 2))
        signal_power = float(np.mean(central ** 2))
        snr = float(10.0 * np.log10((signal_power + 1e-12) / (noise_power + 1e-12)))
    else:
        noise_power = np.mean(noise ** 2)
        signal_power = np.mean(central ** 2)
        if noise_power == 0:
            snr = float("inf")
        elif signal_power == 0:
            snr = float("-inf")
        else:
            snr = float(10.0 * np.log10(signal_power / noise_power))
    frame_length = max(1, int(0.02 * sample_rate))
    hop_length = max(1, frame_length // 2)
    stop = max(1, len(values) - frame_length + 1) if no_movement else len(values) - frame_length
    silent_frames = sum(
        np.sqrt(np.mean(values[start:start + frame_length] ** 2)) < 0.01
        for start in range(0, stop, hop_length)
    )
    silence_percentage = float(silent_frames * hop_length / sample_rate / duration * 100.0)
    return {
        "duration": float(duration),
        "silence_percentage": silence_percentage,
        "zero_crossing_rate": float(crossings / len(values)),
        "snr_db": snr,
        "crest_factor": crest_factor,
        "spectral_rolloff": rolloff,
        "spectral_centroid": centroid,
        "rms_energy": float(rms),
        "spectral_bandwidth": bandwidth,
        "peak_frequency": peak_frequency,
    }
