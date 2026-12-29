"""Validate a recording manifest without reading clinical metadata or audio."""
from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath

CLASS_LABELS = ("L", "LD", "NoM")
REQUIRED_COLUMNS = ("recording_id", "participant_id", "audio_path", "label", "outer_fold")
OPTIONAL_COLUMNS = ("randomization_index",)
MAX_RANDOMIZATION_INDEX = (1 << 63) - 1


class ManifestError(ValueError):
    """A manifest cannot be used for participant-independent evaluation."""


def validate_manifest_headers(headers: Sequence[str] | None) -> tuple[str, ...]:
    """Require identity/fold columns and allow the perturbation index column."""
    if headers is None:
        raise ManifestError("The manifest must have a header row.")
    columns = tuple(headers)
    if any(not isinstance(name, str) or not name.strip() for name in columns):
        raise ManifestError("Column names must be non-empty text.")
    if len(set(columns)) != len(columns):
        raise ManifestError("Duplicate column names are not allowed.")
    missing = set(REQUIRED_COLUMNS) - set(columns)
    extra = set(columns) - set(REQUIRED_COLUMNS) - set(OPTIONAL_COLUMNS)
    if missing or extra:
        details = []
        if missing:
            details.append("missing: " + ", ".join(sorted(missing)))
        if extra:
            details.append("unexpected: " + ", ".join(sorted(extra)))
        raise ManifestError("Invalid manifest columns (" + "; ".join(details) + ").")
    return columns


def resolve_audio_path(audio_path: str, data_root: str | Path | None = None) -> Path:
    """Resolve a relative manifest path beneath a caller-selected data directory.

    Absolute paths, drive-qualified paths and parent-directory traversal are
    rejected so that a manifest remains portable between installations.
    """
    if not isinstance(audio_path, str) or not audio_path.strip():
        raise ManifestError("audio_path must be non-empty text.")
    value = audio_path.strip().replace("\\", "/")
    windows_path = PureWindowsPath(value)
    relative = PurePosixPath(value)
    if windows_path.drive or relative.is_absolute() or ".." in relative.parts:
        raise ManifestError("audio_path must be relative and remain inside the data directory.")
    if str(relative) == ".":
        raise ManifestError("audio_path must identify a file.")
    root = Path.cwd() if data_root is None else Path(data_root)
    candidate = root.joinpath(*relative.parts)
    # Resolve symlinks as well as lexical path components before checking containment.
    try:
        candidate.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ManifestError("audio_path resolves outside the data directory.") from exc
    return candidate


def validate_manifest_rows(
    rows: Iterable[Mapping[str, object]],
    *,
    data_root: str | Path | None = None,
    require_files: bool = False,
) -> list[dict[str, str | int]]:
    """Return normalized rows after checking identities, labels and outer folds.

    Each participant must belong to one outer fold in the range 1 to 5. A
    subset may contain fewer folds. File existence is checked only when
    ``require_files`` is true. Returned audio paths stay relative; the selected
    local data directory is never added to the manifest.
    """
    normalized: list[dict[str, str | int]] = []
    recording_ids: set[str] = set()
    participant_folds: dict[str, int] = {}
    randomization_indices: set[int] = set()
    for row_number, row in enumerate(rows, start=2):
        if not isinstance(row, Mapping):
            raise ManifestError(f"Row {row_number}: expected a mapping of column names to values.")
        validate_manifest_headers(tuple(row.keys()))
        values: dict[str, str | int] = {}
        for column in REQUIRED_COLUMNS:
            value = row[column]
            if value is None or isinstance(value, bool) or isinstance(value, (list, tuple, dict)):
                raise ManifestError(f"Row {row_number}: {column} must have one non-empty value.")
            text = str(value).strip()
            if not text:
                raise ManifestError(f"Row {row_number}: {column} must not be empty.")
            values[column] = text

        recording_id = str(values["recording_id"])
        participant_id = str(values["participant_id"])
        if recording_id in recording_ids:
            raise ManifestError(f"Row {row_number}: duplicate recording_id.")
        if values["label"] not in CLASS_LABELS:
            raise ManifestError(f"Row {row_number}: label must be L, LD or NoM.")
        fold_text = str(values["outer_fold"])
        if fold_text not in {"1", "2", "3", "4", "5"}:
            raise ManifestError(f"Row {row_number}: outer_fold must be an integer from 1 to 5.")
        fold = int(fold_text)
        if participant_id in participant_folds and participant_folds[participant_id] != fold:
            raise ManifestError(f"Row {row_number}: a participant appears in more than one outer fold.")

        audio_path = str(values["audio_path"])
        resolved = resolve_audio_path(audio_path, data_root)
        if require_files and not resolved.is_file():
            raise ManifestError(f"Row {row_number}: the audio file does not exist under the data directory.")
        values["audio_path"] = str(PurePosixPath(audio_path.replace("\\", "/")))
        values["outer_fold"] = fold
        if "randomization_index" in row:
            raw_index = row["randomization_index"]
            text_index = str(raw_index).strip()
            if isinstance(raw_index, bool) or not text_index.isascii() or not text_index.isdecimal():
                raise ManifestError(f"Row {row_number}: randomization_index must be a nonnegative integer.")
            randomization_index = int(text_index)
            if randomization_index > MAX_RANDOMIZATION_INDEX or randomization_index in randomization_indices:
                raise ManifestError(f"Row {row_number}: randomization_index must be unique and fit a signed 64-bit integer.")
            values["randomization_index"] = randomization_index
            randomization_indices.add(randomization_index)
        recording_ids.add(recording_id)
        participant_folds[participant_id] = fold
        normalized.append(values)

    if not normalized:
        raise ManifestError("The manifest must contain at least one recording.")
    return normalized


def load_manifest(
    path: str | Path,
    *,
    data_root: str | Path | None = None,
    require_files: bool = False,
) -> list[dict[str, str | int]]:
    """Read and validate a UTF-8 CSV manifest; accept a UTF-8 byte-order mark."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        validate_manifest_headers(reader.fieldnames)
        return validate_manifest_rows(reader, data_root=data_root, require_files=require_files)
