import tempfile
import unittest
from pathlib import Path

import numpy as np

from earbud_swallowing.data import RecordingDataset
from earbud_swallowing.representations import (
    FeatureMatrix, HANDCRAFTED_NAMES, audio_windows, extract_feature_matrix,
    load_feature_matrix, logmel_stats, mfcc_stats, pool_embedding_statistics,
    save_feature_matrix, window_handcrafted,
)


def dataset_for_audio(audio, labels=None, sample_rate=32000):
    labels = ["L"] * len(audio) if labels is None else labels
    rows = [dict(recording_id=f"record_{i}", participant_id=f"participant_{i}",
                 audio_path=f"audio_{i}.wav", label=label, outer_fold=i % 5 + 1)
            for i, label in enumerate(labels)]
    return RecordingDataset(rows, audio, sample_rate=sample_rate)


class RepresentationTests(unittest.TestCase):
    def test_constant_log_mel_has_known_mfcc_and_zero_deltas(self):
        spectrum = np.full((64, 25), 2.0)
        values = mfcc_stats(spectrum)
        self.assertEqual(values.shape, (80,))
        self.assertAlmostEqual(values[0], 16.0)
        np.testing.assert_allclose(values[1:], 0, atol=1e-12)
        statistics = logmel_stats(spectrum)
        np.testing.assert_array_equal(statistics[:64], 2.0)
        np.testing.assert_array_equal(statistics[64:], 0.0)

    def test_frame_grid_includes_centered_end_frame_and_short_tiling(self):
        short = np.arange(96000, dtype=np.float32)
        windows = audio_windows(short)
        self.assertEqual(len(windows), 1)
        self.assertEqual(len(windows[0][1]), 128000)
        np.testing.assert_array_equal(windows[0][1][:96000], short)
        np.testing.assert_array_equal(windows[0][1][96000:], short[:32000])
        exact = audio_windows(np.ones(128000, dtype=np.float32))
        self.assertEqual([start for start, _ in exact], [0, 1])
        self.assertEqual([len(audio) for _, audio in exact], [128000, 127680])

    def test_window_silence_convention_is_finite_and_preserves_frame_bound(self):
        vector = window_handcrafted(np.zeros(128000, dtype=np.float32))
        self.assertTrue(np.isfinite(vector).all())
        np.testing.assert_array_equal(vector[:-1], 0.0)
        self.assertAlmostEqual(vector[-1], 99.5)

    def test_handcrafted_order_and_actual_sampling_rate(self):
        rate = 8000
        audio = (0.1 * np.sin(2 * np.pi * 500 * np.arange(rate) / rate)).astype(np.float32)
        dataset = dataset_for_audio([audio], sample_rate=rate)
        matrix = extract_feature_matrix(dataset, "handcrafted")
        self.assertEqual(matrix.names, HANDCRAFTED_NAMES)
        self.assertEqual(matrix.values.shape, (1, 10))
        self.assertAlmostEqual(matrix.values[0, 0], 1.0)
        self.assertAlmostEqual(matrix.values[0, matrix.names.index("peak_frequency")], 500.0)
        with self.assertRaises(ValueError):
            extract_feature_matrix(dataset, "mfcc_window")

    def test_safe_archive_realigns_recording_identifiers(self):
        dataset = dataset_for_audio([np.ones(32), np.ones(64)])
        matrix = FeatureMatrix(np.array([[1.0], [2.0], [4.0]]), np.array([0, 1, 1]),
                               ("embedding",), "panns_window", "window", {}, ("record_0", "record_1"))
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "features.npz"
            save_feature_matrix(matrix, target)
            loaded = load_feature_matrix(target, dataset.subset([1, 0]))
        np.testing.assert_array_equal(loaded.recording_indices, [1, 0, 0])
        np.testing.assert_array_equal(loaded.values[:, 0], [1.0, 2.0, 4.0])
        pooled = pool_embedding_statistics(loaded)
        np.testing.assert_array_equal(pooled.values, [[3.0, 1.0], [1.0, 0.0]])

    def test_missing_and_nonfinite_features_are_rejected(self):
        with self.assertRaises(ValueError):
            FeatureMatrix(np.ones((1, 1)), np.array([0]), ("x",), "custom", "window").validate(2)
        with self.assertRaises(ValueError):
            FeatureMatrix(np.array([[np.nan]]), np.array([0]), ("x",), "custom", "recording").validate(1)


if __name__ == "__main__":
    unittest.main()
