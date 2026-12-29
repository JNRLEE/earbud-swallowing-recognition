# Input data

Clinical recordings and participant metadata are not included. Authorized users supply a CSV manifest and prepared WAV files. The code uses participant grouping only to validate evaluation splits; descriptive clinical fields are not required by this interface.

## Manifest

Use UTF-8 text with one recording per row and these required columns:

| Column | Meaning |
|---|---|
| `recording_id` | Unique identifier for a recording |
| `participant_id` | Opaque grouping identifier; all recordings from a participant must share one outer fold |
| `audio_path` | Relative path to a WAV file under a user-supplied data directory |
| `label` | One of `L`, `LD`, or `NoM` |
| `outer_fold` | Integer from 1 to 5 |

The optional `randomization_index` column is a unique nonnegative integer used for per-recording noise and boundary seeds. To reproduce an existing study, use its supplied original index. If the column is absent, the loader uses the original manifest row position. Subsets retain these indices rather than renumbering recordings.

This header is a format example only:

```csv
recording_id,participant_id,audio_path,label,outer_fold
```

Identifiers should not encode names, dates of birth, hospital numbers, or recording dates. Keep the manifest and its audio files outside version control. Real identifiers, per-recording results, and clinical attributes should not be added to example files. The CLI resolves audio paths beneath `--data-root`, or beneath the manifest's own directory when no root is supplied.

## Audio

The study input was single-channel 16-bit PCM WAV at 32,000 samples per second. Resampling or gain changes alter the input distribution and require separate evaluation. Prepared clinical audio may contain manual edits that cannot be recovered from the analysis code alone.

The NoM analysis window is 15 s, with center-cropping or symmetric zero-padding as described in [Methods](methods.md). The network's shorter analysis windows are taken after this task-specific preparation.

## Reproducing study results

Exact cohort membership and original participant-fold assignments are supplied with authorized study data, not generated from the manifest example. Replacing them with a new random split creates a different evaluation. New training runs may also differ numerically from the published predictions.

Keep the supplied row order and participant aliases unchanged for exact resampling and inner-split behavior. Grouped splitters use the ordering of participant labels, and bootstrap participant order follows first appearance in the manifest. A data custodian replacing identifiers with aliases must preserve the corresponding group ordering.

## Local feature and prediction files

Feature archives use NumPy `.npz` files with `values`, `recording_indices`, `feature_names`, `recording_ids`, `representation`, `unit`, and JSON `provenance` fields. Arrays contain no Python objects. Recording features have one row per recording; window features retain a recording index for every window. Imported archives are realigned by their unique recording IDs and their representation and unit are checked.

Prediction CSV files contain `recording_id`, `participant_id`, `label`, `outer_fold`, `prediction`, `prob_L`, `prob_LD`, and `prob_NoM`. The reader checks identifiers and metadata against the manifest. Estimator decision labels are preserved, including SVM decisions that differ from probability argmax.

Feature caches, fitted model files and per-recording predictions may contain clinical information even when audio is absent. They are local analysis outputs and are not part of the source-code release.

The synthetic demonstration contains no clinical recordings, participant metadata, or pretrained classifier. It tests software behavior only.
