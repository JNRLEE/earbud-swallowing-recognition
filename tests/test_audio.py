import tempfile
import unittest
from pathlib import Path
import wave

import numpy as np

from earbud_swallowing.audio import load_wav, loop_tile, rest_window


class AudioTests(unittest.TestCase):
    def test_pcm_scaling_and_rate(self):
        samples = np.array([-32768, -1, 0, 32767], dtype="<i2")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(32000)
                handle.writeframes(samples.tobytes())
            audio, rate = load_wav(path)
            np.testing.assert_array_equal(audio, samples.astype(np.float32) / 32768.0)
            self.assertEqual(rate, 32000)
            with self.assertRaises(ValueError):
                load_wav(path, expected_sample_rate=16000)

    def test_rest_crop_and_asymmetric_remainder(self):
        np.testing.assert_array_equal(rest_window(np.arange(10), 1, 4), np.arange(3, 7))
        np.testing.assert_array_equal(rest_window(np.array([1, 2]), 1, 5), [0, 1, 2, 0, 0])

    def test_short_waveform_is_looped(self):
        np.testing.assert_array_equal(loop_tile(np.array([1, 2, 3]), 8), [1, 2, 3, 1, 2, 3, 1, 2])
        with self.assertRaises(ValueError):
            loop_tile(np.array([]), 8)


if __name__ == "__main__":
    unittest.main()
