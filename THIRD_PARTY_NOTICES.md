# Third-party software and models

The original study code is covered by the [MIT License](LICENSE). This distribution contains no bundled third-party source code, model weights, or clinical data. Installed dependencies remain subject to their respective licenses; the study code's license does not relicense those dependencies or external models.

## Dependencies

- [NumPy](https://numpy.org/): array operations and signal calculations.
- [SciPy](https://scipy.org/): scientific computing utilities.
- [scikit-learn](https://scikit-learn.org/): evaluation metrics.
- [joblib](https://joblib.readthedocs.io/): locally fitted comparison-model artifacts.
- [threadpoolctl](https://github.com/joblib/threadpoolctl): numerical thread limits.
- [PyTorch](https://pytorch.org/): optional convolutional-network definition.

Dependency versions are specified by the package configuration. Installing a dependency does not transfer its license to this repository or replace its attribution requirements.

## Comparisons reported in the study

The following tools and models were used for comparison analyses in the manuscript. The optional adapters use installed official packages or caller-supplied source and checkpoint files. Installing the core package does not download these weights. Tested inputs and environments are described in [Pretrained models](docs/pretrained_models.md).

- **openSMILE and eGeMAPSv02.** Feature extraction used openSMILE 2.6.0. The official project distinguishes private, research, and educational use from commercial-product use. Consult the [openSMILE license documentation](https://audeering.github.io/opensmile-python/#license) before reuse.
- **PANNs CNN14.** The study used the AudioSet-pretrained `Cnn14_mAP=0.431.pth` checkpoint. See the [official code](https://github.com/qiuqiangkong/audioset_tagging_cnn) and [checkpoint record](https://zenodo.org/records/3987831). Code and checkpoint terms should be checked separately when preparing a distribution.
- **WavTokenizer.** A frozen audio-codec encoder was used as an additional comparison. See the [official project](https://github.com/jishengpeng/WavTokenizer). Its source code and selected checkpoint require separate provenance and license checks before redistribution.

External checkpoints should be obtained from their original distributors with the selected file version and checksum recorded. They are not relicensed as part of this software.
