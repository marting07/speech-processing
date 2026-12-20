# Saved Feature Extraction Contract

## Purpose

ANN and persisted HMM models must receive features extracted with the same settings
as their training features. Equal matrix dimensions alone do not establish this:
two MFCC matrices may have identical widths but different pre-emphasis, hop sizes,
frequency limits, or filter banks.

`extraction_config.py` owns profile recovery, compatibility validation, formatting,
and dispatch to the existing DSP functions. No new DSP/ML library is introduced.
The numerical feature algorithms in `speech_dsp.py` are unchanged by this work.
Online HMM, DTW, proximity search, and Kalman workflows are not changed.

## Version 1 Fields

Every profile contains `version=1`, `feature_type`, `sampling_rate_hz`, `frame_ms`,
`hop_ms`, `pre_emphasis`, and `window="hamming"`. The window name identifies the
existing implementation; this version does not change its window formula.

Additional fields depend on the feature family:

| Feature | Saved Fields | Output Width |
| --- | --- | --- |
| MFCC | `num_filters`, `num_coefficients`, `fmin_hz`, `fmax_hz`, `n_fft` | `num_coefficients` |
| Bark | `num_bands` (the 16 implemented fixed bands) | 16 |
| LPC | `order` | `order` |
| Wavelet | `min_scale`, `max_scale` | `max_scale - min_scale + 1` |

Only relevant fields participate in compatibility comparisons. For example, a UI
wavelet-scale change does not invalidate an MFCC model. Unsupported profile
versions, windows, fields, nonfinite values, invalid frame/hop sample counts,
out-of-Nyquist MFCC limits, and metadata/matrix-width disagreements are rejected.
LPC order must be smaller than the frame length in samples. MFCC coefficient count
must not exceed filter count, and FFT length must not be shorter than the frame.

New dictionary saves record the actual MFCC coefficient count and FFT length.
`build_entry` accepts optional `mel_coefficients` and `mfcc_n_fft` for custom
extractors; by default they are inferred from matrix width and frame size.

## Training Rules

1. Select one feature type and collect usable labeled matrices of that type.
2. Recover a profile for every record and validate its declared output width.
3. Require one identical profile across all selected usable records, including
   ANN hold-out records. Mixed settings produce an error naming conflicting fields.
4. If metadata is incomplete, list all assumed fields. In the UI, ask for explicit
   confirmation, defaulting to **No**, before training with those assumptions.
5. Save `extraction_config` and `extraction_assumptions` with the trained model.

No incompatible records are silently dropped to make a model train. Other feature
types are ignored as before. Unlabeled or empty/non-matrix feature records remain
unusable; nonfinite matrices are rejected. To resolve a mixed profile, use a
separate compatible dictionary or regenerate features from source audio using one
configuration. Do not merely edit metadata to claim compatibility unless the
original extraction settings are independently known.

### Incomplete Legacy Records

Missing common fields use documented application defaults: 8000 Hz, 30 ms frames,
10 ms hops, pre-emphasis 0.97, and the implemented Hamming window. These are
assumptions, not recovered facts, and remain visible after model save/load.

- MFCC coefficient count is observable from matrix width. Missing filter count
  assumes `max(15, matrix_width)`; missing limits assume 80-4000 Hz. These assumptions
  still must be valid for the record's sampling rate.
- Missing MFCC `n_fft` means the historical extractor's frame-sized FFT:
  `int(sampling_rate_hz * frame_ms / 1000)`. This is a known API default, rather
  than the current UI's frame setting.
- LPC order is inferred from matrix width when absent.
- Bark count is inferred from matrix width but must equal the implemented 16 bands.
- Missing wavelet minimum scale assumes 6; maximum scale is inferred from the
  minimum and matrix width when absent.

Explicit and assumed values may coexist only when their resulting profiles match.
Approval does not verify the assumptions. Regenerate features when their true
settings cannot be established. Backend-only training has no dialog: callers must
inspect `extraction_assumptions` and explicitly decide whether assumptions are
acceptable for their experiment.

## Live Query Rules

The ANN and persisted-HMM screens display a separate **Model DSP** summary after
training/loading, including feature-specific settings and any assumed fields.

For models with a saved profile:

1. Record and segment the utterance using the normal workflow.
2. Extract the selected segment with `extract_with_config`, using the model's
   saved parameters instead of `_current_params()`.
3. Require the recording's actual sample rate to equal the saved rate. No implicit
   resampling or reinterpretation occurs. The current app records at 8000 Hz; models
   trained for another rate require corresponding recordings or regenerated
   dictionary features and retraining at the app's rate.
4. Verify feature dimensions before ANN pooling/classification or HMM scoring.

Changing DSP controls or applying a preset after training does not alter a loaded
model's feature extraction. Controls still affect recording segmentation and the
other application modes. This contract begins at the selected audio segment; it
does not save segmentation thresholds, microphone gain, dataset loader processing,
or a speaker-independent split.

### Models Without A Saved Profile

Older `.ann.gz` and `.hmm.gz` files still load without modifying their weights.
Their profiles remain `None`/absent: loading or re-saving does not invent settings.
Before live classification, the UI displays the unknown-settings warning and asks
whether to use the current DSP settings **for this query only**, defaulting to
**No**. Width mismatches are rejected even with consent. Retraining from verified
dictionary metadata is the recommended migration.

This rule is separate from ANN split persistence. A model without saved split
membership cannot run **Test ANN**. A model with a saved split but no extraction
profile can still evaluate the exact stored dictionary features, but cannot verify
their historical extraction metadata; retrain to add that guarantee.

For newly trained ANN models, **Test ANN** checks the dictionary's recovered
profile against the saved model profile in addition to fingerprint membership.
Metadata-only changes can therefore invalidate an experiment even when its feature
numbers were left unchanged.

## Reproduce Without The UI

Use the complete ANN experiment in [ANN Recognition](ann_recognition.md), passing
`dataset.extraction_config` and `dataset.extraction_assumptions` to `train_ann`.
Calling `train_ann` with only arbitrary vector arrays remains supported but cannot
establish their original audio extraction settings.

For either persisted-HMM type, `train_persisted_hmm_models` recovers and stores the
profile automatically. Raw-audio inference then follows this pattern:

```python
from extraction_config import extract_with_config
from speech_hmm_persist import load_hmm_bundle, query_persisted_hmm

bundle = load_hmm_bundle("trained_models/hmm_continuous_mfcc.hmm.gz")
# audio_samples is the selected mono segment; audio_fs is its actual rate.
features = extract_with_config(audio_samples, audio_fs, bundle["extraction_config"])
label, score, ranking = query_persisted_hmm(bundle, features)
```

The feature-vector/matrix classification APIs cannot infer extraction settings
from their numeric inputs; callers supplying precomputed features must honor the
saved contract themselves.

## Verification

```bash
QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -v
```

`test_extraction_config.py` checks all four feature types, custom FFT/filter/LPC/
wavelet settings, profile consistency, metadata-only changes, sample rates,
invalid configurations, persistence, and legacy flags. `test_model_extraction_ui.py`
checks model-owned query extraction, legacy consent/cancellation, and preserving
existing models after rejected training. These are correctness checks, not a
corpus recognition-accuracy benchmark.
