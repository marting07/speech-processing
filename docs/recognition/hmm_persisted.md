# HMM Persisted Recognition (Pre-trained Bundles)

## Objective

Train HMM models offline once, persist them, and later run inference without re-training at compare time.

Implementation reference: `speech_hmm_persist.py`.

## Why This Mode

Compared with online HMM mode, this separates:
- training phase
- inference phase

This is better for repeatability and deployment-like workflows.

## Training Phase

Inputs:
- Dictionary entries
- feature type (`mfcc`/`bark`/`lpc`/`wavelet`)
- model type (`discrete` or `continuous`)
- `n_states`, `n_iters`, and `codebook_size` for discrete mode

Process:
1. Validate one compatible extraction profile across dictionary records, then group
   sequences by label. Reject mixed profiles; explicitly acknowledge legacy
   defaults when metadata is incomplete. See [the saved extraction contract](extraction_contract.md).
2. If discrete:
   - train the shared codebook with from-scratch k-means using only nonempty sequences with at least two frames, as in online HMM
   - quantize sequences
   - train one discrete HMM per label
3. If continuous:
   - train one Gaussian HMM per label
   - pool posterior-weighted means and variances across all utterances, including between-utterance variation; see [Continuous Gaussian Updates From Scratch](./hmm_online.md#continuous-gaussian-updates-from-scratch)
4. Pack bundle metadata + models.

Outputs:
- Bundle dict containing model parameters per label.

## Persistence

The writer syncs a temporary file and atomically replaces the target. Load only
trusted bundles: the gzip payload is deserialized with Python pickle.

- Save/load compressed bundle (`.hmm.gz`) with:
  - model type
  - feature type
  - extraction configuration and any assumed legacy fields
  - optional codebook
  - per-label HMM parameters.

### After The Continuous-Variance Correction

New continuous training uses the corrected shared trainer in `speech_hmm.py`. Existing bundles remain readable, and loading them does not change their saved parameters. To apply the correction to a previously trained continuous model, run **Train Persisted HMM** from the same dictionary and feature configuration, then **Save HMM Bundle**. No raw-audio re-import or feature regeneration is required for this variance-only change. Discrete HMM training and bundle format are unchanged.

### After The Log-Domain Likelihood Correction

Continuous scoring and forward/backward training now operate in log space; see [the log-domain recurrences](./hmm_online.md#continuous-likelihood-and-posteriors-in-log-space). Loaded bundles immediately use the corrected scorer without a format migration or feature regeneration. However, loading does not repair parameters learned with the old variance or underflow-prone training updates: retrain and save those bundles to apply both training corrections.

Continuous models with no finite query likelihood are omitted from the ranking. If none remain, recognition returns no match instead of choosing the first label from an artificial score-floor tie. Discrete scoring is unchanged. Recognition accuracy on the full dictionary must still be measured on held-out utterances.

## Inference Phase

1. Extract query features using the bundle's saved feature type and DSP profile,
   ignoring current UI DSP settings. Reject sampling-rate and width mismatches.
   Legacy bundles without profiles require explicit consent to use current settings
   for a live query; retraining is recommended.
2. Score query against each label model:
   - discrete: quantize then forward log-likelihood
   - continuous: Gaussian forward log-likelihood
3. Rank by score descending.
4. Predict top label.

## Reimplementation Experiment Steps

1. Freeze dictionary snapshot.
2. Train bundle and save to disk.
3. Evaluate on held-out utterances:
   - load bundle
   - extract features
   - score all labels
   - compute Top-1 accuracy.
4. Report:
   - training time (offline)
   - model file size
   - per-query inference time.

## Comparison Recommendation

Compare persisted HMM against:
- DTW baseline
- online HMM
- ANN
- proximity index + DTW

using same feature type and same test split.
