import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly

from earbud_swallowing.embeddings import (
    _batched_embeddings, extract_embeddings, resample_encoder_audio, verify_checkpoint,
)
from earbud_swallowing.data import RecordingDataset

try:
    import torch
except ImportError:
    torch = None


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_hash_is_checked_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "weights.bin"
            source.write_bytes(b"synthetic bytes for checksum validation")
            expected = hashlib.sha256(source.read_bytes()).hexdigest()
            self.assertEqual(verify_checkpoint(source, expected), expected)
            with self.assertRaisesRegex(ValueError, "differs"):
                verify_checkpoint(source, "0" * 64)
            with self.assertRaises(ValueError):
                verify_checkpoint(source, "bad")

    def test_polyphase_encoder_resampling_preserves_source_convention(self):
        audio = np.random.default_rng(4).normal(0, 0.01, 3201).astype(np.float32)
        expected = resample_poly(audio.astype(np.float64), 3, 4, window=("kaiser", 5.0)).astype(np.float32)
        np.testing.assert_array_equal(resample_encoder_audio(audio), expected)


@unittest.skipIf(torch is None, "PyTorch is an optional dependency")
class EncoderAdapterTests(unittest.TestCase):
    def test_variable_window_lengths_are_batched_without_padding(self):
        class EchoModel(torch.nn.Module):
            def forward(self, values):
                return {"embedding": values.mean(1, keepdim=True).repeat(1, 2048)}
        windows = [np.ones(32, dtype=np.float32), np.full(24, 2, dtype=np.float32),
                   np.full(32, 3, dtype=np.float32)]
        actual = _batched_embeddings(EchoModel(), windows, "panns", "cpu", 2)
        np.testing.assert_array_equal(actual[:, 0], [1, 2, 3])

    def test_extraction_records_hash_and_window_identity_without_local_paths(self):
        class TestModel(torch.nn.Module):
            def forward(self, values):
                return {"embedding": values.mean(1, keepdim=True).repeat(1, 2048)}
        rows = [dict(recording_id="synthetic_record", participant_id="synthetic_participant",
                     audio_path="signal.wav", label="L", outer_fold=1)]
        dataset = RecordingDataset(rows, [np.ones(128000, dtype=np.float32)])
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "weights.bin"
            source.write_bytes(b"synthetic bytes; a mock encoder is used by this test")
            with patch("earbud_swallowing.embeddings.load_panns", return_value=TestModel()):
                matrix = extract_embeddings(dataset, "panns", source)
        self.assertEqual(matrix.values.shape, (2, 2048))
        np.testing.assert_array_equal(matrix.recording_indices, [0, 0])
        self.assertEqual(matrix.provenance["checkpoint_filename"], "weights.bin")
        self.assertEqual(len(matrix.provenance["checkpoint_sha256"]), 64)
        self.assertNotIn("source_path", matrix.provenance)


if __name__ == "__main__":
    unittest.main()
