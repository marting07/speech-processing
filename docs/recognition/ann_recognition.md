# ANN Recognition (From Scratch)

## Objective

Classify isolated words with a from-scratch feed-forward neural network trained on dictionary-derived features.

Implementation reference: `speech_ann.py` and ANN mode in `speech_recognition_app.py`.

## Input Representation

Variable-length feature sequence `X in R^(T x D)` is converted to fixed vector:
- `x = [mean(X), std(X)] in R^(2D)`

No deep-learning library is used for model logic.

## Network Architecture

Single-hidden-layer MLP:
- Input: `2D`
- Hidden: `H` units, ReLU
- Output: `C` classes, softmax

`C = len(idx_to_label)` uses the complete dictionary label vocabulary, not
`max(y_train) + 1`. Class IDs must be contiguous integers `0..C-1`, and every
training target must belong to that mapping. Thus a class absent from a manually
supplied training subset still has an output neuron; it cannot be learned without
examples. The UI split below ensures that every dictionary class is trained.

Parameters:
- `W1 in R^(2D x H)`, `b1 in R^H`
- `W2 in R^(H x C)`, `b2 in R^C`

## Training (SGD + Backprop)

Per mini-batch:
1. Forward:
   - `z1 = xW1 + b1`
   - `a1 = ReLU(z1)`
   - `z2 = a1W2 + b2`
   - `p = softmax(z2)`
2. Loss:
   - cross-entropy with one-hot labels.
3. Backward:
   - gradients for `W2,b2,W1,b1`.
4. Update:
   - `theta <- theta - lr * grad`.

Normalization:
- Train-set mean/std saved in model and reused at inference.

## Class-Preserving Train/Test Split

`create_ann_evaluation_split` uses **speaker groups (v2)** when every usable
entry has a nonempty `speaker_id`. Shuffle sorted speaker IDs with the split
seed. Hold out whole groups, skipping any that would remove a label from
training. After reaching the target size, accept only groups adding test
labels. Neither the exact ratio nor full test coverage is guaranteed.
An identical recording fingerprint assigned to different speakers is rejected.
In either protocol, identical feature matrices with conflicting labels are invalid.

If any speaker ID is missing, the following **recording-only split (v1)**
applies to the entire dataset:

`stratified_train_test_split_indices(y, test_ratio, seed)` is handwritten using
NumPy indexing and seeded shuffling, without a machine-learning splitting library.
`create_ann_evaluation_split(dataset, test_ratio, seed)` applies it to unique
records and expands duplicate groups afterward. Copies of the same labeled
feature matrix always stay together. In the steps below, `n` counts distinct
records in each class, not copies of a duplicate record.

1. Visit class IDs in sorted order and shuffle that class's example indices.
2. For a class with `n >= 2` examples, choose
   `n_test = min(n - 1, max(1, round(n * test_ratio)))`.
3. Put the first `n_test` records and all their copies in test; put the rest in training.
4. Keep a singleton (`n = 1`) exclusively in training.
5. Shuffle the combined train and test index arrays separately.

The ratio must be finite and strictly between zero and one. Every input example
appears exactly once, the partitions are disjoint, and training retains every
class. Each class with at least two distinct records has test examples. Per-class
rounding, duplicate grouping, and these minimum counts mean that the total test
fraction may differ from the requested ratio. Python's `round` uses ties-to-even.

For example, class counts `[20, 2, 1]` at ratio `0.2` produce test counts
`[4, 1, 0]` and training counts `[16, 1, 1]`. Accuracy covers only the first two
classes, not the singleton. The UI reports the number of training-only labels;
collect additional distinct utterances to include them in test evaluation.

If every class has only one distinct record, training remains possible, but test accuracy is
`n/a`, stored test metrics are `None`, and neither action substitutes training
accuracy for test accuracy.

## Persisted Experiment Identity

Both **Train ANN**'s immediate test metrics and later **Test ANN** evaluations use
the same held-out membership. There is no second random split. Changing the UI's
test ratio only affects the next training run, not the current model's test set.

`prepare_ann_dataset` computes a SHA-256 fingerprint for each usable record:

```text
header = ASCII JSON [feature_type, label, [num_frames, num_features]]
matrix = contiguous little-endian float64 bytes in frame order
sample_id = SHA256(header + NUL byte + matrix)
```

Positive and negative zero are canonicalized to positive zero. Hashing uses
Python's standard `hashlib`; it is an identity check, not a recognition method.
The full feature matrix is hashed, not only its pooled mean/std. Legacy MFCC
lists and equivalent structured MFCC rows have the same identity. Nonfinite
features and mixed dimensions are rejected before training.

The model's optional `evaluation_split` contains:
- metadata version (`1` or `2`); v2 also stores a signature of the
  recording-to-speaker assignments, checked along with speaker disjointness on reload
- ordered `train_ids` and `test_ids`, including duplicate multiplicity
- the training-time test ratio and split seed (`13` in the UI).

`resolve_ann_test_set(model, dictionary)` performs the following checks:

1. Require saved split metadata; do not infer a split for an older model.
2. Pool current entries of the model's feature type, encoding labels with the
   model's saved `idx_to_label`, never a newly alphabetically assigned mapping.
3. Reject unknown labels. Compare the current fingerprint multiset with the
   union of saved train and test multisets, including occurrence counts.
4. Require the model's feature dimensions. Resolve test records in their saved
   order and evaluate only those records using the saved normalization.

Dictionary reordering, JSON formatting changes, equivalent MFCC schema changes,
unrelated annotations, and entries of other feature types do not invalidate the experiment.
Adding/removing usable records of the selected type, changing labels or feature
matrices, and changing duplicate counts do invalidate it. **Test ANN** then clears
stale metrics and asks you to restore the original records or retrain. It never
silently scores a reduced or newly sampled test set.

Version 1 does not establish speaker independence. Version 2 depends on
verified speaker metadata; neither protocol infers a shared source from
alternate preprocessing of a recording. Repeatedly tuning settings against this test
set also compromises its independence; use a separate validation set for tuning.

## Inference

1. Extract selected feature sequence from segment using the model's saved DSP
   profile, not the current UI controls. See [the extraction contract](extraction_contract.md).
2. Convert to pooled vector.
3. Normalize with model stats.
4. Forward pass and argmax probability.

## Persistence

Model save/load via compressed pickle (`.ann.gz`) includes:
- weights/biases
- normalization stats
- feature type
- label map
- extraction configuration and visible legacy assumptions, when available
- versioned evaluation split metadata, when available.

The compressed-pickle container is unchanged and the split field is optional.
Models without split metadata still load and can classify new segments, but **Test ANN** is unavailable
because their original held-out membership is unknown. Models without extraction
metadata require explicit confirmation before querying with current DSP settings.
Retrain and save to enable
persisted evaluation; loading or re-saving an old model cannot reconstruct it.
Malformed, unsupported, or overlapping split metadata is rejected on load.
Only load trusted pickle files; pickle is not safe for untrusted model downloads.

## Reimplementation Experiment Steps

1. Build dictionary and pick feature type.
2. Convert entries to `(X,y)` vectors.
3. Create the class-preserving, duplicate-grouped split above with seed `13`.
4. Train MLP with selected hyperparameters.
5. Evaluate accuracy/loss only on that split's test indices, if any. Do not draw a new split for an independent score.
6. Save model, reload it, and click **Test ANN**: metrics must match the immediate
   training-time test metrics. Keep the experiment dictionary snapshot to reproduce
   the score. No audio or feature snapshot is embedded in the model.
7. Record and segment a new utterance and use **Classify Selected Segment** for inference.

Equivalent backend-only experiment (run from the repository root):

```python
from pathlib import Path
from dictionary_store import load_dictionary
from speech_ann import (
    prepare_ann_dataset, create_ann_evaluation_split, train_ann,
    evaluate_ann, resolve_ann_test_set, save_ann_model, load_ann_model,
)

dictionary = load_dictionary("speech_dictionary.json")
dataset = prepare_ann_dataset(dictionary, "mfcc")
# Review incomplete records before accepting documented default assumptions.
allow_legacy_defaults = False
if dataset.extraction_assumptions and not allow_legacy_defaults:
    raise ValueError(f"Review legacy extraction assumptions: {dataset.extraction_assumptions}")
split, train, test = create_ann_evaluation_split(dataset, test_ratio=0.2, seed=13)
model, history = train_ann(
    dataset.X[train], dataset.y[train], dataset.idx_to_label, "mfcc",
    hidden_dim=64, epochs=120, lr=0.01, batch_size=16, seed=13,
    extraction_config=dataset.extraction_config,
    extraction_assumptions=dataset.extraction_assumptions,
)
model.evaluation_split = split
before = evaluate_ann(model, dataset.X[test], dataset.y[test]) if test.size else None
Path("trained_models").mkdir(exist_ok=True)
path = "trained_models/ann_mfcc.ann.gz"
save_ann_model(model, path)
loaded = load_ann_model(path)
X_test, y_test = resolve_ann_test_set(loaded, dictionary)
after = evaluate_ann(loaded, X_test, y_test) if y_test.size else None
assert before == after
print(after if after is not None else "No held-out samples")
```

## Practical Notes

- If many classes exist, increase hidden units and epochs.
- Class imbalance strongly affects ANN accuracy; rebalance labels when possible.

## Regression Checks

Run from the repository root with the project's dependencies installed:

```bash
QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -p 'test_ann*.py' -v
```

Checks cover full-vocabulary output sizing, evaluation of a class absent from a
manual training subset, singleton policy, unequal class sizes, deterministic
disjoint splits, duplicate grouping, invalid inputs, model save/load, exact metric
reproduction, dictionary reordering/changes, saved-map encoding, legacy models,
MFCC/Bark/LPC/wavelet records, and UI behavior when there is no test set. These are
synthetic correctness checks, not corpus recognition results.
