"""Dataset alignment, protocol windowing and perturbation index checks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from earbud_swallowing.audio import SAMPLE_RATE
from earbud_swallowing.data import RecordingDataset, load_dataset
from earbud_swallowing.synthetic import create_example
from earbud_swallowing.validation import ManifestError, validate_manifest_rows


def dataset_fixture():
    rows = [{"recording_id": f"recording_{i}", "participant_id": f"participant_{i // 3}",
             "audio_path": f"audio/{i}.wav", "label": label, "outer_fold": i // 3 + 1,
             "randomization_index": i + 100}
            for i, label in enumerate(("L", "LD", "NoM", "L", "LD", "NoM"))]
    return RecordingDataset(rows, [np.zeros(64, dtype=np.float32) for _ in rows])


class DatasetTests(unittest.TestCase):
    def test_subset_preserves_row_identity_and_randomization(self):
        data = dataset_fixture()
        selected = data.subset([5, 0])
        self.assertEqual(selected.recording_ids.tolist(), ["recording_5", "recording_0"])
        self.assertEqual(selected.randomization_indices.tolist(), [105, 100])
        self.assertIs(selected.raw_waveforms[0], data.raw_waveforms[5])
        self.assertEqual(selected.duration_control_bounds, data.duration_control_bounds)
        changed = selected.with_waveforms([np.ones(12), np.ones(24)], sample_rate=8000)
        self.assertEqual(changed.sample_rate, 8000)
        self.assertEqual(changed.randomization_indices.tolist(), [105, 100])
        np.testing.assert_array_equal(changed.reference_durations_seconds, selected.reference_durations_seconds)
        self.assertEqual(changed.duration_control_bounds, data.duration_control_bounds)
        self.assertEqual(len(data.waveforms[5]), 64)

    def test_invalid_randomization_indices_and_participant_leakage_fail(self):
        data = dataset_fixture()
        with self.assertRaises(ValueError):
            data.subset([0, 0])
        with self.assertRaises(ValueError):
            RecordingDataset(data.rows, data.waveforms, randomization_indices=np.arange(6))
        for value in ("-1", "1.5", "", str(1 << 63)):
            rows = [dict(row) for row in data.rows]
            rows[0]["randomization_index"] = value
            with self.assertRaises(ManifestError):
                validate_manifest_rows(rows)
        rows = [dict(row) for row in data.rows]
        rows[3]["participant_id"] = rows[0]["participant_id"]
        with self.assertRaises(ManifestError):
            validate_manifest_rows(rows)

    def test_loader_retains_raw_nom_before_protocol_window(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = create_example(Path(directory) / "example", participants_per_fold=1, seconds=0.1)
            data = load_dataset(manifest)
            self.assertEqual(len(data), 15)
            self.assertEqual(set(data.folds), {1, 2, 3, 4, 5})
            for row, analyzed, raw in zip(data.rows, data.waveforms, data.raw_waveforms):
                if row["label"] == "NoM":
                    self.assertEqual(len(analyzed), 15 * SAMPLE_RATE)
                    self.assertGreater(len(raw), len(analyzed))
                else:
                    self.assertIs(analyzed, raw)
            with self.assertRaises(FileExistsError):
                create_example(manifest.parent)


if __name__ == "__main__":
    unittest.main()
