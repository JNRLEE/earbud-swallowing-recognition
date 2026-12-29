"""Command-line entry points for local training, comparisons and evaluation."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import logging
import sys
from pathlib import Path

import numpy as np

from . import __version__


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


def _positive_integer(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return result


def _nonnegative_integer(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("Use a nonnegative integer")
    return result


@contextmanager
def _run_logging(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("earbud_swallowing")
    previous_level, previous_propagation = logger.level, logger.propagate
    handlers = [logging.FileHandler(output / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stderr)]
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield
    except Exception:
        logger.exception("Command failed")
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagation


def _data_arguments(parser):
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=_positive_integer, default=1,
                        help="numerical-library thread limit (default: 1)")


def _evaluation_arguments(parser, *, positive_only=False):
    parser.add_argument("--bootstrap-replicates", default=2000,
                        type=_positive_integer if positive_only else _nonnegative_integer,
                        help="participant bootstrap repetitions (default: 2000)")


def build_parser() -> argparse.ArgumentParser:
    from .comparisons import DEFAULT_MODELS, available_models
    from .representations import REPRESENTATIONS

    parser = argparse.ArgumentParser(description="Tools for an in-ear swallowing study")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="check the front end with generated noise")
    demo.add_argument("--output", type=Path, default=Path("outputs/demo"))
    example = commands.add_parser("make-example", help="generate nonclinical WAV inputs and a five-fold manifest")
    example.add_argument("--output", type=Path, default=Path("outputs/example"))
    example.add_argument("--participants-per-fold", type=_positive_integer, default=2)
    example.add_argument("--seconds", type=float, default=4.25)
    example.add_argument("--seed", type=_nonnegative_integer, default=2042)
    validate = commands.add_parser("validate-manifest", help="check a local recording manifest")
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--data-root", type=Path)
    validate.add_argument("--check-files", action="store_true")

    train = commands.add_parser("train-cnn", help="nested participant-independent CNN training and OOF evaluation")
    _data_arguments(train)
    _evaluation_arguments(train)
    train.add_argument("--device", default="auto")
    train.add_argument("--max-epochs", type=_positive_integer, default=60)
    train.add_argument("--inner-folds", type=_positive_integer, default=4)
    train.add_argument("--seeds", nargs="+", type=_nonnegative_integer, default=[0, 1, 2])
    train.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
    train.add_argument("--batch-size", type=_positive_integer, default=32)
    train.add_argument("--no-mixed-precision", action="store_true")
    train.add_argument("--no-resume", action="store_true")

    predict = commands.add_parser("predict-cnn", help="re-evaluate CNN checkpoints on their original held-out recordings")
    _data_arguments(predict)
    _evaluation_arguments(predict)
    predict.add_argument("--model-directory", type=Path, required=True)
    predict.add_argument("--device", default="cpu")

    compare = commands.add_parser("compare", help="nested comparison models and recording-level reports")
    _data_arguments(compare)
    _evaluation_arguments(compare)
    compare.add_argument("--models", nargs="+", choices=available_models(), default=list(DEFAULT_MODELS))
    compare.add_argument("--inner-folds", type=_positive_integer, default=4)
    compare.add_argument("--workers", type=int, default=1)
    compare.add_argument("--quick", action="store_true", help="reduced diagnostic grids, not study settings")
    compare.add_argument("--feature-matrix", action="append", default=[], metavar="NAME=FILE")

    extract = commands.add_parser("extract-features", help="extract recording or window features into a local archive")
    _data_arguments(extract)
    extract.add_argument("--representation", choices=REPRESENTATIONS, required=True)

    embeddings = commands.add_parser("extract-embeddings", help="extract frozen embeddings using trusted local model files")
    _data_arguments(embeddings)
    embeddings.add_argument("--encoder", choices=["panns", "wavtokenizer"], required=True)
    embeddings.add_argument("--checkpoint", type=Path, required=True)
    embeddings.add_argument("--source-path", type=Path)
    embeddings.add_argument("--config-path", type=Path)
    embeddings.add_argument("--expected-sha256")
    embeddings.add_argument("--device", default="cpu")
    embeddings.add_argument("--batch-size", type=_positive_integer, default=16)

    evaluate = commands.add_parser("evaluate", help="verify and evaluate an aligned local prediction file")
    _data_arguments(evaluate)
    _evaluation_arguments(evaluate)
    evaluate.add_argument("--predictions", type=Path, required=True)

    robust = commands.add_parser("robustness", help="noise, sampling-rate and recording-boundary experiments")
    _data_arguments(robust)
    _evaluation_arguments(robust, positive_only=True)
    robust.add_argument("--model", choices=["cnn", "handcrafted_rf", "mfcc_window_rf"], default="cnn")
    robust.add_argument("--model-directory", type=Path)
    robust.add_argument("--cnn-directory", type=Path)
    robust.add_argument("--reference-directory", type=Path)
    robust.add_argument("--families", nargs="+", choices=["noise", "sampling_rate", "boundaries"],
                        default=["noise", "sampling_rate", "boundaries"])
    robust.add_argument("--conditions", nargs="+")
    robust.add_argument("--no-matched", action="store_true")
    robust.add_argument("--no-lowband-noise", action="store_true")
    robust.add_argument("--reference-predictions", type=Path)
    robust.add_argument("--cnn-reference-predictions", type=Path)
    robust.add_argument("--rf-reference-predictions", type=Path)
    commands.add_parser("list-models", help="list supported comparison model names")
    return parser


def _compact_evaluation(report: dict, output) -> dict:
    return {
        "output": str(output), "recordings": report["recordings"],
        "participants": report["participants"],
        "accuracy": report["classification"]["accuracy"],
        "macro_f1": report["classification"]["macro_f1"],
    }


def _feature_archives(specifications, dataset):
    from .representations import load_feature_matrix
    result = {}
    for specification in specifications:
        name, separator, path = specification.partition("=")
        if not separator or not name or not path or name in result:
            raise ValueError("Feature matrices use unique NAME=FILE arguments")
        matrix = load_feature_matrix(path, dataset)
        if matrix.representation != name:
            raise ValueError("Feature archive representation differs from its command-line name")
        result[name] = matrix
    return result


def _execute_workflow(args):
    from .data import load_dataset
    from .reporting import read_predictions, save_evaluation

    dataset = load_dataset(args.manifest, args.data_root)
    if args.command == "train-cnn":
        import torch
        from .training import TrainingConfig, run_training

        torch.set_num_threads(args.threads)
        config = TrainingConfig(
            seeds=tuple(args.seeds), folds=tuple(args.folds), max_epochs=args.max_epochs,
            inner_splits=args.inner_folds, batch_size=args.batch_size, device=args.device,
            mixed_precision=not args.no_mixed_precision, resume=not args.no_resume,
        )
        result = run_training(dataset, args.output, config)
        settings_match = (config.seeds == (0, 1, 2) and config.folds == (1, 2, 3, 4, 5)
                          and config.max_epochs == 60 and config.inner_splits == 4 and config.batch_size == 32)
        metadata = {**result["metadata"], "settings_match_protocol": settings_match,
                    "clinical_results_reproduced": False}
        report = save_evaluation(dataset.subset(result["selected_indices"]), result["probabilities"],
                                 args.output, metadata, args.bootstrap_replicates)
        return _compact_evaluation(report, args.output)
    if args.command == "predict-cnn":
        import torch
        from .training import predict_oof

        torch.set_num_threads(args.threads)
        result = predict_oof(dataset, args.model_directory, device=args.device)
        report = save_evaluation(dataset.subset(result["selected_indices"]), result["probabilities"],
                                 args.output, {"inference": "original held-out recordings"}, args.bootstrap_replicates)
        return _compact_evaluation(report, args.output)
    if args.command == "compare":
        from .comparisons import ComparisonConfig, run_comparisons

        config = ComparisonConfig(tuple(args.models), args.inner_folds, args.workers, args.quick,
                                  args.bootstrap_replicates)
        result = run_comparisons(dataset, args.output, config,
                                 feature_matrices=_feature_archives(args.feature_matrix, dataset))
        return {"output": str(args.output), "models": {
            name: _compact_evaluation(report, args.output / name) for name, report in result["models"].items()}}
    if args.command == "extract-features":
        from .representations import extract_feature_matrix, save_feature_matrix

        matrix = extract_feature_matrix(dataset, args.representation)
        save_feature_matrix(matrix, args.output)
        return {"output": str(args.output), "representation": matrix.representation, "shape": list(matrix.values.shape)}
    if args.command == "extract-embeddings":
        import torch
        from .embeddings import extract_embeddings
        from .representations import save_feature_matrix

        torch.set_num_threads(args.threads)
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        matrix = extract_embeddings(dataset, args.encoder, args.checkpoint, source_path=args.source_path,
                                    config_path=args.config_path, expected_sha256=args.expected_sha256,
                                    device=device, batch_size=args.batch_size)
        save_feature_matrix(matrix, args.output)
        return {"output": str(args.output), "representation": matrix.representation,
                "shape": list(matrix.values.shape), "provenance": matrix.provenance}
    if args.command == "evaluate":
        probabilities, predictions = read_predictions(dataset, args.predictions, return_predictions=True)
        report = save_evaluation(dataset, probabilities, args.output, bootstrap_replicates=args.bootstrap_replicates,
                                 predictions=predictions)
        return _compact_evaluation(report, args.output)
    from .robustness import run_robustness, run_robustness_comparison

    options = {"families": tuple(args.families), "matched": not args.no_matched,
               "lowband_noise": not args.no_lowband_noise, "conditions": args.conditions,
               "bootstrap_replicates": args.bootstrap_replicates}
    if args.cnn_directory is not None or args.reference_directory is not None:
        if args.cnn_directory is None or args.reference_directory is None or args.model_directory is not None:
            raise ValueError("Paired robustness needs both model directories and no single-model directory")
        if args.reference_predictions is not None:
            raise ValueError("Use separate CNN and RF reference prediction files for a paired run")
        result = run_robustness_comparison(
            dataset, args.output, cnn_directory=args.cnn_directory, reference_directory=args.reference_directory,
            cnn_reference_probabilities=None if args.cnn_reference_predictions is None else read_predictions(dataset, args.cnn_reference_predictions),
            rf_reference_probabilities=None if args.rf_reference_predictions is None else read_predictions(dataset, args.rf_reference_predictions),
            **options,
        )
        return {"output": str(args.output), "cnn_runs": len(result["cnn"]["results"]),
                "reference_runs": len(result["handcrafted_rf"]["results"]), "paired_contrasts": len(result["contrasts"])}
    if args.model_directory is None:
        raise ValueError("Supply a model directory or both CNN and reference directories")
    if args.cnn_reference_predictions is not None or args.rf_reference_predictions is not None:
        raise ValueError("Use --reference-predictions for a single-model run")
    result = run_robustness(dataset, args.output, model_directory=args.model_directory, model=args.model,
                            reference_probabilities=None if args.reference_predictions is None else read_predictions(dataset, args.reference_predictions),
                            **options)
    return {"output": str(args.output), "model": result["model"], "runs": len(result["results"]),
            "clinical_results_reproduced": result["clinical_results_reproduced"]}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            report = run_demo(args.output)
        elif args.command == "make-example":
            from .synthetic import create_example

            manifest = create_example(args.output, participants_per_fold=args.participants_per_fold,
                                      seconds=args.seconds, seed=args.seed)
            report = {"manifest": str(manifest), "input": "generated noise, not clinical recordings",
                      "clinical_results_reproduced": False}
        elif args.command == "validate-manifest":
            from .validation import load_manifest

            root = args.manifest.resolve().parent if args.data_root is None else args.data_root
            rows = load_manifest(args.manifest, data_root=root, require_files=args.check_files)
            report = {
                "recordings": len(rows),
                "participants": len({row["participant_id"] for row in rows}),
                "outer_folds": sorted({int(row["outer_fold"]) for row in rows}),
                "files_checked": args.check_files,
            }
        elif args.command == "list-models":
            from .comparisons import available_models

            report = {"models": list(available_models())}
        else:
            from threadpoolctl import threadpool_limits

            log_directory = args.output.parent if args.command.startswith("extract-") else args.output
            with _run_logging(log_directory), threadpool_limits(limits=args.threads):
                report = _execute_workflow(args)
        from .reporting import json_safe

        print(json.dumps(json_safe(report), indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
