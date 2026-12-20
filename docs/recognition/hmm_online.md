# HMM Online Recognition (Train-at-Compare)

## Objective

Recognize isolated words with HMMs where models are trained on-the-fly from current dictionary entries each time recognition is executed.

Implementation references:
- `speech_hmm.py`
- call path in `speech_recognition_app.py::compare_audio`

## Model Family

Two variants:
1. `hmm-discrete`
2. `hmm-continuous` (diagonal Gaussian emissions)

Both use left-right topology:
- state `i` can stay at `i` or move to `i+1`.

## Discrete HMM Pipeline

1. Gather frames only from nonempty training sequences with at least two frames. Omit labels with no eligible sequence.
2. Learn codebook with from-scratch k-means (`_kmeans_codebook`).
3. Quantize each feature frame to symbol index (`_quantize_sequence`).
4. Train one HMM per label via Baum-Welch (`_train_discrete_hmm`):
   - forward/backward with scaling
   - gamma/xi accumulation
   - update `pi`, `A`, `B`
5. Quantize query sequence.
6. Score each label model with forward log-likelihood.
7. Predict label with highest log-likelihood.

## Continuous HMM Pipeline

1. For each label, collect feature sequences.
2. Initialize per-state Gaussian params by temporal partitioning.
3. Train via Baum-Welch-style updates (`_train_continuous_hmm`):
   - update `pi`, `A`, means `mu`, variances `var`
4. Score query by forward log-likelihood.
5. Predict label with highest score.

### Continuous Gaussian Updates From Scratch

For each state and feature dimension, pool frames from **all utterances of the label**. Let `gamma[r,t,s]` be the posterior occupancy of state `s` for frame `t` in utterance `r`:

```text
G[s]       = sum over r,t of gamma[r,t,s]
mu[s,k]    = sum over r,t of gamma[r,t,s] * x[r,t,k] / G[s]
var[s,k]   = max(0, sum over r,t of gamma[r,t,s] * (x[r,t,k] - mu[s,k])^2 / G[s]) + 0.001
```

The `0.001` term is the existing additive variance regularization, not an estimate of the training data's variation. States with zero occupancy keep their previous mean and variance.

`_merge_weighted_moments` implements these pooled statistics without a ready-made statistics or HMM library. For each utterance it computes weighted mass, mean, and centered sum of squares (`M2`). It anchors the mean calculation to a frame value to avoid summing large absolute offsets. Then it merges the utterance into the accumulated state statistics:

```text
G_new  = G_old + G_batch
delta  = mean_batch - mean_old
mean_new = mean_old + delta * G_batch / G_new
M2_new = M2_old + M2_batch + delta^2 * G_old * G_batch / G_new
```

The final correction term preserves **between-utterance** variation. Averaging only variances computed around each utterance's own mean loses this term. For example, equal-length constant utterances at `-5` and `+5` have mean `0` and regularized variance `25.001`, not `0.001`.

To reproduce the regression checks:

```bash
python3 -m unittest discover -s tests -p 'test_hmm_variance.py' -v
```

The tests include posterior-weighted, unequal-length utterances, zero occupancy, large offsets, and both recognition workflows.

### Continuous Likelihood And Posteriors In Log Space

The continuous backend computes diagonal Gaussian **log densities directly**. It never takes the logarithm of an already underflowed density:

```text
log_b[t,s] = -0.5 * (D * log(2*pi)
                    + sum over k of log(var[s,k])
                    + sum over k of (x[t,k] - mu[s,k])^2 / var[s,k])
LSE(v) = max(v) + log(sum(exp(v - max(v))))
```

`_logsumexp` is handwritten with NumPy array primitives, not a library HMM or log-sum-exp method. An all-impossible slice returns `-inf`, and zero initial/transition probabilities remain `log(0) = -inf`; no epsilon likelihood floor is added.

The forward pass normalizes in log space each frame, keeping intermediate values near zero rather than accumulating a very large negative number into every state:

```text
raw[0,s] = log(pi[s]) + log_b[0,s]
raw[t,s] = LSE over i of (log_alpha[t-1,i] + log(A[i,s])) + log_b[t,s]
log_c[t] = LSE over s of raw[t,s]
log_alpha[t,s] = raw[t,s] - log_c[t]
log_likelihood = sum over t of log_c[t]
```

For a finite-likelihood sequence, the matching backward and training updates are:

```text
log_beta[T-1,s] = 0
log_beta[t,i] = LSE over j of (log(A[i,j]) + log_b[t+1,j] + log_beta[t+1,j]) - log_c[t+1]
gamma[t,s] = exp(log_alpha[t,s] + log_beta[t,s] - LSE over s of (log_alpha[t,s] + log_beta[t,s]))
log_xi[t,i,j] = log_alpha[t,i] + log(A[i,j]) + log_b[t+1,j] + log_beta[t+1,j]
xi[t,i,j] = exp(log_xi[t,i,j] - LSE over all i,j of log_xi[t,i,j])
```

Only normalized relative posteriors are exponentiated. `gamma` supplies the pooled moments above; `xi` supplies transition counts. Continuous training keeps forbidden left-right transitions exactly zero. Impossible sequences have likelihood `-inf`, supply no training statistics, and are not returned as persisted recognition matches. Non-finite Gaussian inputs or non-positive variances raise an explicit error instead of producing a NaN ranking. Gaussian densities can exceed one, so positive log-likelihoods are valid; these scores are not confidence percentages.

Reproduce the likelihood regression tests with:

```bash
python3 -m unittest discover -s tests -p 'test_hmm_likelihood.py' -v
```

They independently enumerate state paths to verify likelihoods and posteriors, and cover long 15-dimensional queries, underflowing emissions, very large densities, training statistics, saved bundles, and unchanged discrete scoring. These synthetic checks do not establish recognition accuracy on the full speech corpus; use held-out utterances for that experiment.

## Reimplementation Steps

1. Fix feature type and extraction parameters.
2. Group dictionary sequences by label.
3. Train models at inference time (current design).
4. Evaluate on held-out utterances.
5. Report:
   - accuracy
   - average compare latency (includes re-training cost).

## Important Note

This mode is intentionally expensive because training is done during compare; use the persisted-HMM mode when you need offline-trained reusable models.
