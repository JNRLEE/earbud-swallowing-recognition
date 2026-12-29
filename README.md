# Earbud swallowing activity recognition

Research code accompanying *Feasibility of recognizing swallowing-related activity with the internal microphone of a commercial earbud: a subject-independent evaluation in 207 participants*.

The package provides participant-independent CNN training and evaluation, comparison models, and robustness experiments for noise, sampling rate, and recording boundaries. Clinical recordings, participant metadata, individual study predictions, and trained clinical weights are not distributed.

## Installation

Use Python 3.10 or later from the repository directory. The CNN and optional encoder workflows were tested with Python 3.11 and PyTorch 2.5.1.

```bash
python -m pip install -e .
```

Install the optional network dependency for CNN training and inference:

```bash
python -m pip install -e ".[cnn]"
```

## Software check

```bash
python -m earbud_swallowing demo --output outputs/demo
python -m earbud_swallowing make-example --output outputs/example
```

The example contains generated noise and arbitrary task labels. It can exercise training and evaluation without patient data; its scores do not describe clinical performance.

See [the workflow commands](docs/workflows.md) for a short example covering training, comparison models, and perturbation tests, followed by commands using the study defaults. [Pretrained models](docs/pretrained_models.md) documents optional eGeMAPS, PANNs, and WavTokenizer inputs.

## Data

The study used mono, 16-bit WAV recordings sampled at 32 kHz. Clinical data are available only through the corresponding author, subject to institutional approval. See [the input format](docs/data_format.md) for the manifest fields expected by the code.

Recomputing study results requires the authorized recordings, labels, participant grouping, and original fold assignments. The synthetic example can be run without these materials.

## Methods

The primary model reads 4-s log-mel windows and averages window probabilities for each recording. The labels are L (swallow-only tasks), LD (tasks containing mastication and swallowing), and NoM (No Movement). These are instructed-task labels, not diagnoses of aspiration or dysphagia severity.

[Methods and limitations](docs/methods.md) describe the analysis settings and provenance. The study parameters are recorded in [configs/study.json](configs/study.json). The command-line defaults preserve the primary protocol; reduced epochs, fewer seeds, or `--quick` comparisons are diagnostic runs.

Training estimates normalization and class weights within each training partition. Outer folds are supplied with authorized data, and all recordings from a participant remain together. Local checkpoints, feature archives, and prediction files are analysis outputs and should stay outside version control.

The exploratory whole-recording CNN, clinical subgroup reports, footprint benchmarks, and manuscript-specific figure/table builders are not included. The fixed-window training, reference comparisons, and acoustic perturbation commands are executable without the original development repository.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests use generated inputs. Tests that require PyTorch are skipped when it is absent. No test downloads a model or needs clinical recordings.

## Citation and license

Citation metadata are provided in [CITATION.cff](CITATION.cff). The associated manuscript is not yet published.

The original study code is licensed under the [MIT License](LICENSE). Dependencies and external models retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md).
