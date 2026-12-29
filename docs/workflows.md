# Training and evaluation commands

Run commands from an installed checkout. Outputs stay local. The default numerical thread limit is one; `--threads` changes it. Long-running commands append progress to `run.log` in the output directory.

## Short software check

```bash
python -m pip install -e ".[cnn]"
python -m earbud_swallowing make-example --output outputs/example
python -m earbud_swallowing train-cnn outputs/example/manifest.csv --output outputs/cnn-check --device cpu --max-epochs 1 --inner-folds 2 --seeds 0 --bootstrap-replicates 10
python -m earbud_swallowing compare outputs/example/manifest.csv --output outputs/comparison-check --models handcrafted_rf duration_only mfcc_window_rf --quick --inner-folds 2 --bootstrap-replicates 10
python -m earbud_swallowing robustness outputs/example/manifest.csv --output outputs/robustness-check --cnn-directory outputs/cnn-check --reference-directory outputs/comparison-check/handcrafted_rf --conditions white_10dB rate_8000 symmetric_2s --no-matched --no-lowband-noise --bootstrap-replicates 10
```

These reduced settings test operation across all five outer folds. The inputs are generated noise with arbitrary labels, so scores have no clinical interpretation. Use a fresh directory for a different dataset or training configuration. A nonempty example directory is not overwritten.

## Authorized inputs

Supply prepared WAV files and the [manifest](data_format.md). Below, relative `audio_path` values resolve beneath `local_data/study`:

```bash
python -m earbud_swallowing validate-manifest local_data/study/manifest.csv --data-root local_data/study --check-files
```

The original cohort, participant grouping, row order, and outer folds must come from the data custodian. The software does not reconstruct missing clinical labels, generate replacement study folds, or reproduce manual audio editing.

## Primary CNN

```bash
python -m earbud_swallowing train-cnn local_data/study/manifest.csv --data-root local_data/study --output outputs/cnn --device auto
```

Defaults train seeds 0, 1, and 2 across five outer folds. Four inner participant-disjoint folds select epochs using the earliest maximum validation macro F1 and the ceiling of the median selected epoch. Each final model is refit on its full outer-training partition. Recording probabilities average sliding windows and then seeds.

`training_summary.json` records settings, selected epochs, and artifact names. Local outputs include checkpoints, normalization statistics, curves, and per-seed probabilities. `predictions.csv` contains averaged out-of-fold predictions. `metrics.json` contains classification, activity-versus-rest, calibration, duration-control, and participant-bootstrap summaries.

Interrupted runs resume only when input audio, row identities, and the complete configuration match. Checkpoints and saved probabilities are verified before reuse. Changed settings require a new directory. `--folds` selects a subset for diagnostics; its prediction report covers only that subset.

Re-evaluate saved models on their original held-out recordings:

```bash
python -m earbud_swallowing predict-cnn local_data/study/manifest.csv --data-root local_data/study --model-directory outputs/cnn --output outputs/cnn-recheck --device cpu
```

OOF inference verifies held-out row identities and consistent seeds. Single-checkpoint inference on new waveform arrays is available through Python `training.predict_recordings`; it is separate from held-out evaluation.

## Comparison models

```bash
python -m earbud_swallowing list-models
python -m earbud_swallowing compare local_data/study/manifest.csv --data-root local_data/study --output outputs/reference --models handcrafted_rf duration_only without_duration without_duration_silence
python -m earbud_swallowing compare local_data/study/manifest.csv --data-root local_data/study --output outputs/representations --models mfcc_recording_rf logmel_recording_rf mfcc_window_rf logmel_window_rf handcrafted_window_rf
```

Available classifiers include logistic regression, SVM, random forest, extra trees, and histogram gradient boosting for ten handcrafted features, plus RF/HGB variants for other acoustic representations. Duration sensitivity RF arms retain fixed settings. Nested models preserve their original grids, split seeds, and tie order. `--quick` reduces grids and tree counts for a software check.

Window fits weight each window by the reciprocal of its recording's window count and average probabilities before scoring. LR/SVM scaling is fitted on training features only. SVM classification preserves estimator decisions, which can differ from probability argmax.

Each model has an output folder with selected parameters, fitted estimators, predictions, and metrics. Matched robustness refits reuse selected parameters and verify the original training partition. Load only locally created or trusted fitted artifacts; joblib deserialization can execute code.

Extract a reusable local feature archive:

```bash
python -m earbud_swallowing extract-features local_data/study/manifest.csv --data-root local_data/study --representation mfcc_window --output outputs/features/mfcc_window.npz
python -m earbud_swallowing compare local_data/study/manifest.csv --data-root local_data/study --models mfcc_window_rf --feature-matrix mfcc_window=outputs/features/mfcc_window.npz --output outputs/mfcc-imported
```

Optional eGeMAPS and frozen encoder extraction is described in [Pretrained models](pretrained_models.md). Encoders remain fixed; comparison searches fit only their classifiers.

## Robustness

Run one model or pass both directories for paired CNN-versus-RF changes:

```bash
python -m earbud_swallowing robustness local_data/study/manifest.csv --data-root local_data/study --model cnn --model-directory outputs/cnn --output outputs/cnn-robustness
python -m earbud_swallowing robustness local_data/study/manifest.csv --data-root local_data/study --cnn-directory outputs/cnn --reference-directory outputs/reference/handcrafted_rf --output outputs/paired-robustness
```

Defaults cover white/pink noise at 30, 20, 10, 5, and 0 dB; 16/8 kHz conditions; and symmetric trims, random trims, and quiet-segment extensions. Participants retain their outer folds. NoM is unchanged by boundary perturbations. Rate changes resample NoM before its 15-s window; CNN inputs return to 32 kHz. Combined low-band/noise conditions add noise before resampling.

Clean models are tested on applicable perturbations. Matched conditions refit with clean selected epochs or RF parameters without a new search. Noise-matched models use one fixed seeded 10-dB waveform per recording and are tested across the corresponding SNRs. The CNN low-band/noise follow-up uses models matched to sampling rate.

Choose a subset with `--conditions`, omit matched refits with `--no-matched`, or omit the CNN low-band/noise follow-up with `--no-lowband-noise`. `--families` accepts `noise`, `sampling_rate`, and `boundaries`. The MFCC-window RF follow-up used clean-trained noise tests:

```bash
python -m earbud_swallowing robustness local_data/study/manifest.csv --data-root local_data/study --model mfcc_window_rf --model-directory outputs/representations/mfcc_window_rf --families noise --no-matched --no-lowband-noise --output outputs/mfcc-noise
```

Each train/test condition writes predictions and metrics. Paired reports use shared participant draws for condition-minus-clean changes and CNN-change-minus-RF-change contrasts. Primary contrasts are mismatched 8 kHz, clean-trained white noise at 10 dB, and a symmetric 2-s trim.

When original aligned predictions are available, `--reference-predictions` checks a single model's clean reproduction before perturbation. Paired runs accept `--cnn-reference-predictions` and `--rf-reference-predictions` separately. Otherwise the guard is recorded as unchecked. New runs are not claimed to reproduce the published clinical scores. CNN acceptance requires at least 95% label agreement and macro-F1 difference no greater than 0.010.

## Evaluate saved predictions

```bash
python -m earbud_swallowing evaluate local_data/study/manifest.csv --data-root local_data/study --predictions outputs/cnn/predictions.csv --output outputs/evaluation
```

Identifiers, labels, grouping, folds, and probability columns are checked. Metrics use class order L, LD, NoM; undefined values are JSON `null`. Confidence intervals use 2,000 participant-clustered resamples with seed 2042 by default. Reducing repetitions is a diagnostic choice.

Duration control uses the unrounded intersection of the full cohort's L and LD fifth-to-ninety-fifth percentile intervals. Reference durations and bounds are retained for subgroups and perturbed inputs. Rounded study bounds of 13.13–26.27 s describe the result and are not filtering constants.

The commands exclude the exploratory whole-recording CNN, clinical subgroup scripts, deployment benchmarks, and manuscript figure/table builders. GPU retraining can differ numerically even with identical settings. Original clinical checkpoints are not distributed.
