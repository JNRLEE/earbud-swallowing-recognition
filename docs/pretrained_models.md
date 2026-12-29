# Optional features and frozen encoders

The comparison workflows support eGeMAPSv02 functionals, PANNs CNN14 embeddings, and WavTokenizer encoder embeddings. Clinical audio, feature archives, third-party source trees, and checkpoints are not distributed with this repository. Supply the authorized recording manifest and prepared audio described in [Input data](data_format.md).

Use the official projects and their checkpoint records when obtaining third-party material:

- [openSMILE Python documentation and license](https://audeering.github.io/opensmile-python/#license).
- [PANNs inference package](https://github.com/qiuqiangkong/panns_inference), [original model code](https://github.com/qiuqiangkong/audioset_tagging_cnn), and [CNN14 checkpoint record](https://zenodo.org/records/3987831).
- [WavTokenizer](https://github.com/jishengpeng/WavTokenizer), including the source and checkpoint links maintained by its authors.

Check the source-code and checkpoint terms separately. The study code's MIT License does not change them. In particular, openSMILE distinguishes research and educational use from commercial-product use. Load only trusted third-party code, configurations, and checkpoints: the original WavTokenizer loader deserializes its local checkpoint.

## Tested environment

The adapter checks used 64-bit Python 3.11.18 with the versions in [requirements-embeddings-tested.txt](../requirements-embeddings-tested.txt). Torch and TorchAudio were the 2.5.1 CUDA 12.1 builds; the numerical parity checks ran on CPU with one thread. These are recorded tested versions, not a claim that they are the latest releases or a complete dependency lock for every platform.

Create a separate Python 3.11 environment for these optional tools. Select matching Torch and TorchAudio builds using the [official installation instructions for previous versions](https://pytorch.org/get-started/previous-versions/), then install the tested requirements and this package:

```bash
python -m pip install -r requirements-embeddings-tested.txt
python -m pip install -e . --no-deps
```

The WavTokenizer checkout has its own older training requirements. Applying that file to the core analysis environment would replace the tested NumPy, SciPy and Torch versions. The inference adapter uses the explicit local checkout with the tested stack above; the training-only dependencies of that external project are not required by this adapter.

The examples below use ignored local directories. Keep inputs and generated archives local. The package does not download encoder weights or substitute randomly initialized models when a checkpoint is missing.

## eGeMAPSv02

openSMILE 2.6.0 extracts 88 functionals for each recording or audio window. Both use the prepared 32 kHz input. Windowed extraction uses the same frame-aligned grid as the fixed-window CNN. Nonfinite functionals in an all-zero window are set to zero; nonfinite values from other inputs stop the workflow.

```bash
python -m earbud_swallowing extract-features local_data/manifest.csv --data-root local_data/prepared --representation egemaps_recording --output outputs/features/egemaps_recording.npz
python -m earbud_swallowing extract-features local_data/manifest.csv --data-root local_data/prepared --representation egemaps_window --output outputs/features/egemaps_window.npz
python -m earbud_swallowing compare local_data/manifest.csv --data-root local_data/prepared --models egemaps_recording_rf egemaps_recording_hgb egemaps_window_rf egemaps_window_hgb --feature-matrix egemaps_recording=outputs/features/egemaps_recording.npz --feature-matrix egemaps_window=outputs/features/egemaps_window.npz --output outputs/egemaps
```

## PANNs CNN14

The tested checkpoint is `Cnn14_mAP=0.431.pth` from the linked Zenodo record. The adapter uses `panns-inference` 0.1.1's official `Cnn14` model definition directly, without invoking its automatic label-file download interface. CNN14 retains its own 32 kHz front end: 1,024-sample window, 320-sample hop, 64 mel bands, and 50–14,000 Hz range. The frozen clip embedding has 2,048 dimensions.

```bash
python -m earbud_swallowing extract-embeddings local_data/manifest.csv --data-root local_data/prepared --encoder panns --checkpoint checkpoints/Cnn14_mAP=0.431.pth --expected-sha256 0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31 --device cpu --output outputs/features/panns_window.npz
python -m earbud_swallowing compare local_data/manifest.csv --data-root local_data/prepared --models panns_window_lr panns_recording_lr panns_window_rf panns_recording_rf --feature-matrix panns_window=outputs/features/panns_window.npz --output outputs/panns
```

If the package is not installed, `--source-path` may identify a local official package directory containing `models.py` and `pytorch_utils.py`. A checkpoint with a different checksum may represent a different model and must be documented as such.

## WavTokenizer

The tested source revision is [5cf440d91ac420ca338f117b7003a77450d64730](https://github.com/jishengpeng/WavTokenizer/commit/5cf440d91ac420ca338f117b7003a77450d64730). Supply a local checkout and the matching small 24 kHz checkpoint and configuration. The adapter calls the official local-file loader, resamples each input window from 32 to 24 kHz with polyphase resampling and a Kaiser filter with beta 5, and averages the 512-dimensional continuous encoder output over frames. Quantized tokens and decoder audio are not used.

```bash
python -m earbud_swallowing extract-embeddings local_data/manifest.csv --data-root local_data/prepared --encoder wavtokenizer --source-path local_data/pretrained/WavTokenizer --config-path local_data/pretrained/WavTokenizer/configs/wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml --checkpoint checkpoints/WavTokenizer_small_320_24k_4096.ckpt --expected-sha256 721a204fcfadf720b1136660b466c53d482c63fdfcaa0ac2a824bf2a006217b6 --device cpu --output outputs/features/wavtokenizer_window.npz
python -m earbud_swallowing compare local_data/manifest.csv --data-root local_data/prepared --models wavtokenizer_window_lr wavtokenizer_recording_lr wavtokenizer_window_rf wavtokenizer_recording_rf --feature-matrix wavtokenizer_window=outputs/features/wavtokenizer_window.npz --output outputs/wavtokenizer
```

## Provenance and pooling

| Local file used in validation | SHA-256 |
|---|---|
| `Cnn14_mAP=0.431.pth` | `0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31` |
| `WavTokenizer_small_320_24k_4096.ckpt` | `721a204fcfadf720b1136660b466c53d482c63fdfcaa0ac2a824bf2a006217b6` |
| `wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml` | `b905680939e42c7a2ce1ecdf860f0be5fd05b70787536332c9d80be47a3fa91d` |

Extraction records the checkpoint checksum, configuration checksum when applicable, model-definition checksums and installed package versions in the local feature archive. A matching filename alone is not sufficient provenance. Validate the configuration checksum as well as the checkpoint checksum before using a different local checkout.

Each encoder operates on 4-s windows at a 1-s hop, with waveform tiling for shorter recordings. The end-aligned waveform slice may be up to 320 samples shorter than 4 s; it is not padded. Windows of equal length are batched together.

Window classifiers assign total training weight one to each recording by weighting each window by the inverse window count. Recording probabilities are the mean of their window probabilities. The recording arms pool window embeddings into means and population standard deviations before classification. The supplied window archive is pooled automatically when a recording arm is requested.

Embedding logistic regression fits its scaler on training units only. It selects `C` from `0.001, 0.01, 0.1, 1.0` and class weighting from none or balanced within participant-grouped inner folds. Balanced class weights are calculated at the recording level and multiplied by the inverse-window-count weights. The scaler itself is unweighted. RF uses the documented nested RF grid. No embedding classifier is fitted on outer-test participants.

Generated-input checks matched the original eGeMAPS extraction and both frozen encoders exactly in the tested environment. These checks establish adapter parity; they do not reproduce the study's clinical results. Recomputing those results requires the authorized cohort, prepared recordings, original folds and complete analysis settings.
