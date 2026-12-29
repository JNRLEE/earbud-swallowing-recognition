"""Small command-line checks that do not require study recordings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def run_demo(output: Path) -> dict:
    """Exercise the front end with generated noise, without a trained classifier."""
    from .features import logmel, windowed_logmel

    sample_rate = 32_000
    generator = np.random.default_rng(2042)
    signal = (0.01 * generator.standard_normal(sample_rate * 6)).astype(np.float32)
    spectrogram = logmel(signal)
    windows = windowed_logmel(signal)
    report = {
        "input": "generated Gaussian noise; not a clinical recording",
        "sample_rate_hz": sample_rate,
        "duration_seconds": 6.0,
        "log_mel_shape": list(spectrogram.shape),
        "window_shape": list(windows.shape),
        "all_values_finite": bool(np.isfinite(windows).all()),
        "classifier_applied": False,
        "note": "This checks software operation and does not estimate study performance.",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tools for an in-ear swallowing study")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="check the front end with generated noise")
    demo.add_argument("--output", type=Path, default=Path("outputs/demo"))
    validate = commands.add_parser("validate-manifest", help="check a local recording manifest")
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--data-root", type=Path)
    validate.add_argument("--check-files", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            report = run_demo(args.output)
        else:
            from .validation import load_manifest

            rows = load_manifest(args.manifest, data_root=args.data_root, require_files=args.check_files)
            report = {
                "recordings": len(rows),
                "participants": len({row["participant_id"] for row in rows}),
                "outer_folds": sorted({int(row["outer_fold"]) for row in rows}),
                "files_checked": args.check_files,
            }
        print(json.dumps(report, indent=2))
        return 0
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
