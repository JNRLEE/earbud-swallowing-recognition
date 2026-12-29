import csv
from pathlib import Path
import tempfile
import unittest

from earbud_swallowing.validation import (
    ManifestError,
    REQUIRED_COLUMNS,
    load_manifest,
    resolve_audio_path,
    validate_manifest_headers,
    validate_manifest_rows,
)


def recording(recording_id="demo_recording_a", participant_id="demo_group_a", fold=1, label="L"):
    return {
        "recording_id": recording_id,
        "participant_id": participant_id,
        "audio_path": "audio/example.wav",
        "label": label,
        "outer_fold": fold,
    }


class ManifestTests(unittest.TestCase):
    def test_same_participant_can_have_multiple_recordings_in_one_fold(self):
        rows = validate_manifest_rows([recording(), recording("demo_recording_b")])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["outer_fold"], 1)
        self.assertEqual(rows[0]["audio_path"], "audio/example.wav")

    def test_participant_leakage_is_rejected(self):
        with self.assertRaisesRegex(ManifestError, "more than one outer fold"):
            validate_manifest_rows([recording(), recording("demo_recording_b", fold=2)])

    def test_recording_identity_must_be_unique(self):
        with self.assertRaisesRegex(ManifestError, "duplicate recording_id"):
            validate_manifest_rows([recording(), recording(participant_id="demo_group_b")])

    def test_invalid_rows_are_rejected(self):
        for field, value in [("label", "unknown"), ("label", ""), ("participant_id", None),
                             ("audio_path", " "), ("outer_fold", 0), ("outer_fold", 6),
                             ("outer_fold", "1.0"), ("outer_fold", True)]:
            with self.subTest(field=field, value=value):
                row = recording()
                row[field] = value
                with self.assertRaises(ManifestError):
                    validate_manifest_rows([row])

    def test_header_validation_rejects_missing_duplicate_and_extra_fields(self):
        for headers in [None, (), REQUIRED_COLUMNS[:-1], (*REQUIRED_COLUMNS, "label"),
                        (*REQUIRED_COLUMNS, "additional_field")]:
            with self.subTest(headers=headers):
                with self.assertRaises(ManifestError):
                    validate_manifest_headers(headers)

    def test_parent_traversal_is_rejected(self):
        with self.assertRaises(ManifestError):
            resolve_audio_path("../outside.wav")

    def test_paths_resolve_below_selected_directory_without_entering_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "audio").mkdir()
            (root / "audio" / "example.wav").touch()
            rows = validate_manifest_rows([recording()], data_root=root, require_files=True)
            self.assertEqual(rows[0]["audio_path"], "audio/example.wav")
            self.assertEqual(resolve_audio_path(rows[0]["audio_path"], root), root / "audio" / "example.wav")

    def test_missing_audio_is_optional_until_file_checks_are_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            validate_manifest_rows([recording()], data_root=directory)
            with self.assertRaisesRegex(ManifestError, "does not exist"):
                validate_manifest_rows([recording()], data_root=directory, require_files=True)

    def test_csv_loading_rejects_surplus_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            path.write_text(",".join(REQUIRED_COLUMNS) + "\na,b,audio/example.wav,L,1,extra\n", encoding="utf-8")
            with self.assertRaises(ManifestError):
                load_manifest(path)

    def test_utf8_csv_loading_normalizes_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS)
                writer.writeheader()
                writer.writerow(recording())
            self.assertEqual(load_manifest(path)[0]["label"], "L")

    def test_empty_manifest_is_rejected(self):
        with self.assertRaises(ManifestError):
            validate_manifest_rows([])


if __name__ == "__main__":
    unittest.main()
