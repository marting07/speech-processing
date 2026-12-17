# Shared recognition benchmark

The CLI runs a short Spanish MFCC pilot using the existing dictionary and local MSWC CSV metadata. It compares direct DTW, discrete HMM, continuous HMM and the existing MLP. Existing application modes remain available.

On macOS or Linux with Git installed, from the repository root, run with matching local dictionary and MSWC split metadata. Do not commit the input files or generated manifests.

```bash
python -B recognition_benchmark.py \
  --dictionary /path/to/speech_dictionary.json \
  --dataset /path/to/mswc_microset \
  --output private_experiments/es-pilot
```

The inputs are read in place. Audio decoding and additional feature extraction are unnecessary for this pilot. MFCC settings and numeric matrices are checked for consistency, including the extraction version. Entries without a version are treated as legacy v1; v1 and v2 cannot be mixed. This experiment makes no claim of MFCC invariance to speakers, pitch, noise or recording conditions.

## Protocol

The metadata join uses NFC-normalized language, word and filename. Unknown records, ambiguous joins, invalid rows and missing speaker identifiers cause explicit errors. The speaker grouping uses the corpus SPEAKER field. It does not infer people from clip counts or channels.

The split solver merges related source recordings and exact duplicate matrices, including duplicates across labels. The speaker protocol also merges all records sharing a corpus speaker identifier across words. Fixed seeded optimization uses metadata counts to target 60/20/20 with all classes present and at least two training examples per class. It never uses recognition scores to choose partitions.

Private manifests store ordered memberships, dataset fingerprints, settings and seed. They are ignored by Git and written with directory permission 0700 and file permission 0600. A repeated run over identical inputs must produce identical manifest hashes. Results contain aggregate confusion matrices and support counts. An empty or incomplete set of predictions is an error, not a score.

For each protocol the full 700-clip corpus is partitioned into 420 training, 140 validation and 140 test clips. The bounded pilot selects up to five training clips and one validation/test clip per word using a deterministic hash. This yields 100/20/20 examples with all 20 classes represented. Every classifier uses this identical selection within its protocol.

DTW keeps all 100 training templates. Its anti-diagonal implementation evaluates the existing weighted recurrence exactly and is tested against the original implementation. No proximity index is used. HMM codebooks and parameters are fitted from training entries only. The MLP pools each sequence into feature means and standard deviations and learns its normalization from training vectors only.

The validation grid contains HMM state counts 2 and 3 with two EM iterations and a discrete codebook of 8 centers. The MLP uses 16 hidden units, learning rate 0.03 and 30 or 60 epochs. Validation macro-F1 selects a candidate with Top-1 as tie-breaker. Test metrics are computed after that choice.

## Interpretation

These are separate clip and speaker partitions. Their tests differ, so the difference in accuracy combines speaker exposure, clip selection and training composition. It cannot establish a pure causal speaker effect. A matched-test sensitivity experiment remains future work.

Twenty test clips provide a coarse estimate, with one prediction changing accuracy by five percentage points. This bounded run establishes a reproducible executable baseline. Larger training budgets, repeated seeds and more test examples are needed before comparing model families conclusively. Test latency excludes feature extraction and measures the recognition backend on this Mac. Fit time excludes dataset loading and validation. Validation trials and confusion matrices are available in the aggregate JSON report.

The aggregate report is written locally to `results.json` only after both protocols finish. Private manifests stay alongside it. A directory containing any of these artifacts cannot be reused; choose a new `--output` for each run. When reviewing older outputs, check that both protocols are present and that each `manifest_sha256` matches its manifest file. Use an ignored directory or a custom private directory outside any Git worktree. Inside a worktree, the CLI accepts only ignored, untracked files under `private_experiments/`; it checks the resolved path rather than the spelling of the path.

## Verification

Run the suite with the existing environment and offscreen Qt.

```bash
python -B -m unittest discover -s tests -q
```
