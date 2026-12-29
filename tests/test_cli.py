"""Command-line checks use generated input only."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from earbud_swallowing.cli import main


class CommandLineTests(unittest.TestCase):
    def test_demo_reports_no_clinical_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.redirect_stdout(io.StringIO()):
                status = main(["demo", "--output", directory])
            report = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(status, 0)
        self.assertFalse(report["classifier_applied"])
        self.assertTrue(report["all_values_finite"])
        self.assertEqual(report["window_shape"][1:], [64, 400])


if __name__ == "__main__":
    unittest.main()
