import unittest

import numpy as np

from earbud_swallowing.audio import rest_window
from earbud_swallowing.features import (
    FEATURE_NAMES, handcrafted_features, logmel, mel_filterbank,
    window_starts, windowed_logmel,
)


class FeatureTests(unittest.TestCase):
    def test_silence_log_floor(self):
        result = logmel(np.zeros(32000, dtype=np.float32))
        self.assertEqual(result.shape, (64, 101))
        np.testing.assert_allclose(result, np.log(1e-6), atol=1e-6)

    def test_filterbank_and_end_alignment(self):
        bank = mel_filterbank()
        self.assertEqual(bank.shape, (64, 513))
        self.assertTrue(np.all(bank >= 0))
        self.assertEqual(window_starts(400), [0])
        self.assertEqual(window_starts(401), [0, 1])
        self.assertEqual(window_starts(650), [0, 100, 200, 250])
        with self.assertRaises(ValueError):
            window_starts(399)

    def test_short_waveform_produces_one_complete_input(self):
        audio = np.random.default_rng(10).normal(0, 0.1, 3000).astype(np.float32)
        result = windowed_logmel(audio)
        self.assertEqual(result.shape, (1, 64, 400))
        self.assertTrue(np.isfinite(result).all())

    def test_handcrafted_order_and_rest_conventions(self):
        values = handcrafted_features(rest_window(np.zeros(32000)), no_movement=True)
        self.assertEqual(tuple(values), FEATURE_NAMES)
        self.assertEqual(values["duration"], 15.0)
        self.assertEqual(values["snr_db"], 0.0)
        self.assertEqual(values["spectral_centroid"], 0.0)
        self.assertAlmostEqual(values["silence_percentage"], 99.93333333333334)
        with self.assertRaises(ValueError):
            handcrafted_features(np.zeros(32000), no_movement=True)


if __name__ == "__main__":
    unittest.main()
