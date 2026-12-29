# Input data

Clinical recordings and participant metadata are not included. Authorized users supply a CSV manifest and prepared WAV files. The code uses participant grouping only to validate evaluation splits; descriptive clinical fields are not required by this interface.

## Manifest

Use UTF-8 text with one recording per row and these columns:

| Column | Meaning |
|---|---|
| `recording_id` | Unique identifier for a recording |
| `participant_id` | Opaque grouping identifier; all recordings from a participant must share one outer fold |
| `audio_path` | Relative path to a WAV file under a user-supplied data directory |
| `label` | One of `L`, `LD`, or `NoM` |
| `outer_fold` | Integer from 1 to 5 |

This header is a format example only:

```csv
recording_id,participant_id,audio_path,label,outer_fold
```

Identifiers should not encode names, dates of birth, hospital numbers, or recording dates. Keep the manifest and its audio files outside the repository. Real identifiers, per-recording results, and clinical attributes should not be added to example files.

## Audio

The study input was single-channel 16-bit PCM WAV at 32,000 samples per second. Resampling or gain changes alter the input distribution and require separate evaluation. Prepared clinical audio may contain manual edits that cannot be recovered from the analysis code alone.

The NoM analysis window is 15 s, with center-cropping or symmetric zero-padding as described in [Methods](methods.md). The network's shorter analysis windows are taken after this task-specific preparation.

## Reproducing study results

Exact cohort membership and original participant-fold assignments are supplied with authorized study data, not generated from the manifest example. Replacing them with a new random split creates a different evaluation. New training runs may also differ numerically from the published predictions.

The synthetic demonstration contains no clinical recordings, participant metadata, or pretrained classifier. It tests software behavior only.
