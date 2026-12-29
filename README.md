# Earbud swallowing activity recognition

Research code accompanying *Feasibility of recognizing swallowing-related activity with the internal microphone of a commercial earbud: a subject-independent evaluation in 207 participants*.

This preview contains the audio front end, fixed-window convolutional network, manifest validation, and evaluation utilities. The full training, comparison-model, and robustness workflows are not yet included. Clinical recordings, participant metadata, individual predictions, and trained weights are not distributed.

## Installation

Use Python 3.10 or later from the repository directory:

```bash
python -m pip install -e .
```

Install the optional network dependency to use the model definition:

```bash
python -m pip install -e ".[cnn]"
```

## Example

```bash
python -m earbud_swallowing demo --output outputs/demo
```

The example uses synthetic signals to check data handling and feature extraction. Its output is not a clinical prediction or a reproduction of the study's performance.

## Data

The study used mono, 16-bit WAV recordings sampled at 32 kHz. Clinical data are available only through the corresponding author, subject to institutional approval. See [the input format](docs/data_format.md) for the manifest fields expected by the code.

Recomputing study results requires the authorized recordings, labels, participant grouping, and original fold assignments. The synthetic example can be run without these materials.

## Methods

The primary model reads 4-s log-mel windows and averages window probabilities for each recording. The labels are L (swallow-only tasks), LD (tasks containing mastication and swallowing), and NoM (No Movement). These are instructed-task labels, not diagnoses of aspiration or dysphagia severity.

[Methods and limitations](docs/methods.md) describe the analysis settings and provenance. The study parameters are recorded in [configs/study.json](configs/study.json); this configuration documents the protocol and is not a complete experiment runner.

## Citation and license

Citation metadata are provided in [CITATION.cff](CITATION.cff). The associated manuscript is not yet published.

The original study code is licensed under the [MIT License](LICENSE). This public preview includes the components described above; the remaining study workflows are being prepared for release. Dependencies and external models retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md).
