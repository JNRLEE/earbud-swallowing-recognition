"""Generate nonclinical noise inputs for exercising the complete command sequence."""

from __future__ import annotations

import csv
import wave
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE
from .validation import CLASS_LABELS, OPTIONAL_COLUMNS, REQUIRED_COLUMNS


def create_example(output: str | Path, *, participants_per_fold=2, seconds=4.25, seed=2042) -> Path:
    """Create five participant-disjoint folds with arbitrary synthetic labels.

    The signals are filtered noise with different envelopes, not simulated
    swallowing sounds. Any resulting classifier scores have no clinical meaning.
    An existing nonempty directory is never overwritten.
    """
    if isinstance(participants_per_fold, bool) or not isinstance(participants_per_fold, int) or participants_per_fold < 1:
        raise ValueError("participants_per_fold must be a positive integer")
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive")
    directory = Path(output)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Choose an empty directory for the synthetic example")
    directory.mkdir(parents=True, exist_ok=True)
    audio_directory = directory / "audio"
    audio_directory.mkdir()
    generator = np.random.default_rng(seed)
    rows = []
    for fold in range(1, 6):
        for participant in range(participants_per_fold):
            group = f"participant_{(fold - 1) * participants_per_fold + participant:03d}"
            for label in CLASS_LABELS:
                index = len(rows)
                duration = max(15.5, seconds) if label == "NoM" else seconds + 0.02 * (index % 4)
                count = max(32, int(round(duration * SAMPLE_RATE)))
                noise = generator.standard_normal(count)
                if label == "L":
                    audio = np.convolve(noise, np.ones(17) / 17, mode="same")
                    amplitude = 0.12
                elif label == "LD":
                    audio = np.diff(noise, prepend=noise[0])
                    amplitude = 0.035
                else:
                    audio = noise
                    amplitude = 0.002
                envelope = np.linspace(0.5, 1.0, count)
                audio = np.clip(amplitude * audio * envelope, -0.99, 0.99)
                recording_id = f"recording_{index:04d}"
                relative_path = f"audio/{recording_id}.wav"
                with wave.open(str(directory / relative_path), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(SAMPLE_RATE)
                    handle.writeframes(np.rint(audio * 32768).astype("<i2").tobytes())
                rows.append({
                    "recording_id": recording_id, "participant_id": group,
                    "audio_path": relative_path, "label": label, "outer_fold": fold,
                    "randomization_index": index,
                })
    manifest = directory / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "ABOUT.txt").write_text(
        "Generated noise for software checks. No clinical data or trained model.\n"
        "Labels are arbitrary and performance is not a study result.\n", encoding="utf-8",
    )
    return manifest
