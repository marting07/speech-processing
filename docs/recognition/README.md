# Recognition Systems Reimplementation Guide

This folder documents each recognition system in this project at implementation level, focused on how to reproduce the experiments with **from-scratch logic** (no ready-made ANN/HMM/DTW/indexing libraries).

## Documents

1. [DTW Baseline](./dtw_baseline.md)
2. [HMM Online (Train-at-Compare)](./hmm_online.md)
3. [Proximity Index Recognition](./proximity_indexes.md)
4. [ANN Recognition (From Scratch)](./ann_recognition.md)
5. [HMM Persisted (Pre-trained Bundles)](./hmm_persisted.md)
6. [Saved Feature Extraction Contract](./extraction_contract.md)
7. [Shared recognition benchmark](./shared_benchmark.md)
8. [Isolated Spanish digits: temporal CNN, DTW and continuous HMM](./mozilla-cv7-isolated-digits.md)
9. [Development only: enhancement before segmentation with frozen recognizers](../recognition_67.md)
10. [Connected words: exact Viterbi, synthetic path and boundary checks](./connected_hmm_81.md)
11. [Connected words: edit alignment, WER, CER, boundaries and silence](./connected_metrics_82.md)
12. [Joined real Spanish digits: same-speaker sequences and repeated digits](./connected_digits_83.md)
13. [Insertion diagnostics: full and per-take Viterbi paths, restarts and state durations](./connected_insertions_84.md)
14. [Word opening and duration: exact search, ablations and omission checks](./connected_duration_85.md)
15. [Acoustic silence: training margins, background alarms and word edges](./connected_background_86.md)
16. [Mixed silence: frame-wise probability and density mixtures](./connected_mixture_861.md)
17. [Digit grammars: exact finite-state search and format coverage](./connected_grammar_87.md)
18. [Natural digit strings: private split ledger, whole recordings and paired evaluation](./natural_digits_88.md)
19. [Spanish connected-digit corpora: access conditions, evidence and exclusions](./natural_digit_corpora_88.md)
20. [BIOMEX-DB: paced four- and ten-digit strings with frozen C](./biomex_881.md)
21. [BIOMEX-DB: archive anomalies, label variants and repeated series](./biomex_headers_881.md)
22. [BIOMEX-DB 8.8.2: session 01 coverage and authorized WAV/HTK preparation](./biomex_preparation_882.md)
23. [Isolated-word Transformer: synthetic single-head attention, T.1 and T.2](./transformer_t2.md)
24. [Isolated-word Transformer: multiple heads and sinusoidal positions, T.3](./transformer_t3.md)
25. [Isolated-word Transformer: encoder and analytical gradients, T.4](./transformer_t4.md)
26. [Isolated-word Transformer: coordinate gradients, Adam and synthetic overfit, T.5](./transformer_t5.md)
27. [Isolated-word Transformer: CV7 development training, T.6](./transformer_t6.md)
28. [Eight isolated-word recognizers on paired CV7 development data, T.7](./transformer_t7.md)

[Auditoría de representación acústica de DTW, T.7.1](./transformer_t71.md)

[Auditoría de normalización de los HMM discreto y continuo, T.7.2](./transformer_t72.md)

[Visor de atención del Transformer, T.8](./transformer_t8.md)

[Robustez ante ruido y variación por hablante, T.9](./transformer_t9.md)

[Persistencia y cierre del Transformer, T.10](./transformer_t10.md)

**Personal collection (separate protocol):** [Speech Corpus Studio 8.C1 through 8.C6](corpus_studio.md)
and [reproducible splits and leakage checks 8.C7](corpus_partitions.md).
See [8.C8-v1: canonical exchange contract with HTK-Digits](corpus_exchange_v1.md)
for the specification, [B1](corpus_exchange_b1.md) for synthetic conformance and
[C-pilot5-v1](corpus_pilot5.md) for the opt-in Studio producer. Real capture is pending.

## Shared Experimental Protocol for Isolated Words

1. Fix sampling and frame setup (default in project):
   - `fs=8000 Hz`, `frame=30 ms`, `hop=10 ms`, `window=Hamming`, `pre-emphasis=0.97`.
2. Use a single feature type per experiment (`mfcc` recommended first).
3. Ensure labels are balanced enough across classes.
4. Split data (train/test) with fixed random seed for reproducibility.
5. Track metrics:
   - Top-1 accuracy
   - Per-class accuracy (or confusion matrix)
   - Inference time per utterance
6. Keep experiment metadata:
   - feature type, segmentation parameters, model hyperparameters, dictionary size.

## Reproducibility Checklist

- Use the same dictionary snapshot for all methods being compared.
- Keep feature extraction parameters identical between train and test.
- For ANN and persisted HMM, save and reuse the extraction profile; review any assumed legacy fields before training.
- Keep random seed fixed when training ANN or splitting data.
- Report both performance and compute cost (train/query time).

- [Auditoría funcional por etapas](phase-audit.md)
