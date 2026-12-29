"""Frozen audio embeddings from caller-supplied official code and checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import hashlib
import importlib
import importlib.util
import importlib.metadata
import inspect
import logging
from pathlib import Path
import sys
import types

import numpy as np
from scipy.signal import resample_poly

from .audio import SAMPLE_RATE, validate_audio
from .representations import FeatureMatrix, audio_windows

LOGGER = logging.getLogger(__name__)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint(path: str | Path, expected_sha256: str | None = None) -> str:
    source = Path(path)
    if not source.is_file():
        raise ValueError("Supply an existing local checkpoint; weights are not downloaded")
    actual = file_sha256(source)
    if expected_sha256 is not None:
        if len(expected_sha256) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected_sha256):
            raise ValueError("The expected checkpoint SHA-256 must contain 64 hexadecimal characters")
        if actual.lower() != expected_sha256.lower():
            raise ValueError("The checkpoint SHA-256 differs from the expected value")
    return actual


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install the optional PyTorch dependency for pretrained embedding extraction") from exc
    return torch


def _panns_models(source_path: str | Path | None = None):
    """Load official model definitions without a package initializer that downloads labels."""
    existing = sys.modules.get("panns_inference")
    if source_path is None:
        current_paths = list(getattr(existing, "__path__", []))
        if current_paths:
            package_dir = Path(current_paths[0])
        else:
            spec = importlib.util.find_spec("panns_inference")
            if spec is None or spec.origin is None:
                raise ImportError("Install panns-inference or supply its local package directory")
            package_dir = Path(spec.origin).parent
    else:
        package_dir = Path(source_path).resolve()
        if (package_dir / "panns_inference" / "models.py").is_file():
            package_dir = package_dir / "panns_inference"
    if not (package_dir / "models.py").is_file() or not (package_dir / "pytorch_utils.py").is_file():
        raise ValueError("PANNs source must contain the official models.py and pytorch_utils.py")
    if existing is not None:
        paths = {Path(value).resolve() for value in getattr(existing, "__path__", [])}
        if package_dir.resolve() not in paths:
            raise ValueError("A different PANNs package is already loaded; use a fresh process")
    else:
        package = types.ModuleType("panns_inference")
        package.__path__ = [str(package_dir)]
        package.__package__ = "panns_inference"
        sys.modules["panns_inference"] = package
    return importlib.import_module("panns_inference.models")


def load_panns(checkpoint: str | Path, *, source_path: str | Path | None = None, device: str = "cpu"):
    """Load CNN14 with the study front end and a trusted local state dictionary."""
    torch = _torch()
    official = _panns_models(source_path)
    model = official.Cnn14(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64,
                           fmin=50, fmax=14000, classes_num=527)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "model" not in state:
        raise ValueError("The CNN14 checkpoint must contain the official model state dictionary")
    model.load_state_dict(state["model"], strict=True)
    return model.eval().to(device)


@contextmanager
def _wavtokenizer_source(source_path: str | Path):
    root = Path(source_path).resolve()
    if not (root / "decoder" / "pretrained.py").is_file():
        raise ValueError("Supply a local official WavTokenizer checkout containing decoder/pretrained.py")
    existing = sys.modules.get("decoder")
    if existing is not None:
        paths = {Path(value).resolve() for value in getattr(existing, "__path__", [])}
        if (root / "decoder").resolve() not in paths:
            raise ValueError("A different decoder package is already loaded; use a fresh process")
    inserted = str(root) not in sys.path
    if inserted:
        # Append so that a third-party checkout cannot replace this package's imports.
        sys.path.append(str(root))
    try:
        yield
    finally:
        if inserted:
            sys.path.remove(str(root))


def load_wavtokenizer(checkpoint: str | Path, *, source_path: str | Path, config_path: str | Path,
                      device: str = "cpu"):
    """Use the official local-file loader; load only trusted code, YAML and weights."""
    if not Path(config_path).is_file():
        raise ValueError("Supply the local WavTokenizer configuration used with the checkpoint")
    with _wavtokenizer_source(source_path):
        cls = importlib.import_module("decoder.pretrained").WavTokenizer
        model = cls.from_pretrained0802(str(config_path), str(checkpoint))
    return model.eval().to(device)


def resample_encoder_audio(audio: np.ndarray, source_rate: int = SAMPLE_RATE,
                           target_rate: int = 24000) -> np.ndarray:
    values = validate_audio(audio)
    if source_rate < 1 or target_rate < 1:
        raise ValueError("Sampling rates must be positive")
    if source_rate == target_rate:
        return values
    fraction = Fraction(target_rate, source_rate)
    return resample_poly(values.astype(np.float64), fraction.numerator, fraction.denominator,
                          window=("kaiser", 5.0)).astype(np.float32)


def _batched_embeddings(model, windows: list[np.ndarray], encoder: str, device: str,
                         batch_size: int) -> np.ndarray:
    torch = _torch()
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Embedding batch size must be a positive integer")
    if not windows:
        raise ValueError("At least one input window is required")
    values = [validate_audio(window) for window in windows]
    if encoder == "wavtokenizer":
        values = [resample_encoder_audio(window) for window in values]
    grouped: dict[int, list[int]] = {}
    for index, value in enumerate(values):
        grouped.setdefault(len(value), []).append(index)
    result: list[np.ndarray | None] = [None] * len(values)
    with torch.inference_mode():
        for indices in grouped.values():
            for start in range(0, len(indices), batch_size):
                chosen = indices[start:start + batch_size]
                inputs = torch.from_numpy(np.stack([values[index] for index in chosen])).to(device)
                if encoder == "panns":
                    output = model(inputs)["embedding"]
                else:
                    output = model.feature_extractor.encodec.encoder(inputs.unsqueeze(1)).mean(dim=2)
                embeddings = output.float().cpu().numpy()
                dimension = 2048 if encoder == "panns" else 512
                if embeddings.shape != (len(chosen), dimension) or not np.isfinite(embeddings).all():
                    raise ValueError("Encoder output shape or numerical values differ from the study representation")
                for index, vector in zip(chosen, embeddings):
                    result[index] = vector
    return np.stack(result).astype(np.float64)


def extract_embeddings(dataset, encoder: str, checkpoint: str | Path, *, source_path: str | Path | None = None,
                        config_path: str | Path | None = None, device: str = "cpu", batch_size: int = 16,
                        expected_sha256: str | None = None) -> FeatureMatrix:
    """Extract frozen window embeddings; no model files are fetched or distributed.

    WavTokenizer uses its original local loader, which executes third-party code
    and deserializes its checkpoint. Use only code and files from trusted sources.
    The returned provenance records file hashes without including local paths.
    """
    if encoder not in {"panns", "wavtokenizer"}:
        raise ValueError("Encoder must be panns or wavtokenizer")
    if getattr(dataset, "sample_rate", SAMPLE_RATE) != SAMPLE_RATE:
        raise ValueError("Embedding extraction requires prepared audio at the native sampling rate")
    digest = verify_checkpoint(checkpoint, expected_sha256)
    if encoder == "wavtokenizer" and (source_path is None or config_path is None):
        raise ValueError("WavTokenizer requires explicit local source and configuration paths")
    torch = _torch()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = (load_panns(checkpoint, source_path=source_path, device=device) if encoder == "panns"
             else load_wavtokenizer(checkpoint, source_path=source_path, config_path=config_path, device=device))
    LOGGER.info("Frozen %s encoder loaded; extracting %s recordings", encoder, len(dataset.rows))
    rows, positions = [], []
    for index, audio in enumerate(dataset.waveforms):
        segments = [window for _, window in audio_windows(audio)]
        rows.append(_batched_embeddings(model, segments, encoder, device, batch_size))
        positions.extend([index] * len(segments))
        if (index + 1) % 50 == 0 or index + 1 == len(dataset.waveforms):
            LOGGER.info("Frozen %s embeddings: %s/%s recordings", encoder, index + 1, len(dataset.waveforms))
    dimension = 2048 if encoder == "panns" else 512
    provenance = {"encoder": "PANNs CNN14" if encoder == "panns" else "WavTokenizer continuous encoder",
                  "checkpoint_sha256": digest, "checkpoint_filename": Path(checkpoint).name,
                  "source_sample_rate_hz": SAMPLE_RATE,
                  "encoder_sample_rate_hz": SAMPLE_RATE if encoder == "panns" else 24000,
                  "window_seconds": 4.0, "window_hop_seconds": 1.0,
                  "frozen": True, "embedding_dimension": dimension}
    definitions = {"model_definition_sha256": type(model)}
    if encoder == "wavtokenizer":
        definitions["encoder_definition_sha256"] = type(model.feature_extractor.encodec.encoder)
    for field, cls in definitions.items():
        try:
            definition = Path(inspect.getfile(cls))
        except (TypeError, OSError):
            continue
        if definition.is_file():
            provenance[field] = file_sha256(definition)
    versions = {}
    for package in ("torch", "numpy", "scipy", "panns-inference"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    provenance["package_versions"] = versions
    if config_path is not None:
        provenance["configuration_sha256"] = file_sha256(config_path)
        provenance["configuration_filename"] = Path(config_path).name
    names = tuple(f"{encoder}_{index:04d}" for index in range(dimension))
    return FeatureMatrix(np.concatenate(rows), np.asarray(positions, dtype=np.int64), names,
                         encoder + "_window", "window", provenance,
                         tuple(str(row["recording_id"]) for row in dataset.rows)).validate_for(dataset)
