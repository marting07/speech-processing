"""T.7 paired development-only comparison. No per-recording output."""
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments import transformer_development as dev
from experiments.frozen_digits_67 import LABELS, require
from experiments.isolated_networks_t7 import Control
from speech_processing.recognition import hmm

BASELINE = Path(__file__).resolve().parents[1]/"docs/recognition/transformer_t6_results.json"


def neural(kind, train, labels, seed, order):
    transformer = kind.startswith("transformer_")
    model = dev.WordEncoder(train[0].shape[1], 10, seed=seed) if transformer else Control(kind, seed)
    optimizer = dev.Adam(model.params)
    for indices in order:
        items = [train[i] for i in indices]
        if transformer:
            _, gradients, _ = model.loss_and_gradients(*dev.pack(items), labels[indices])
        else:
            _, gradients = model.loss_and_gradients(items, labels[indices])
        optimizer.step(gradients)

    def predict(x):
        logits, _ = model.forward(*dev.pack([x])) if transformer else model.forward([x])
        require(np.isfinite(logits).all(), "Nonfinite network score")
        return int(logits.argmax())

    return predict, list(model.params.values())


def markov(train, labels, seed):
    discrete = seed is not None
    book = hmm._kmeans_codebook(np.concatenate(train), 32, seed=seed) if discrete else None
    models = []
    for i in range(10):
        rows = [train[j] for j in np.flatnonzero(labels == i)]
        if discrete:
            symbols = [hmm._quantize_sequence(row, book) for row in rows]
            models.append(hmm._train_discrete_hmm(symbols, 5, 32, 5))
        else:
            models.append(hmm._train_continuous_hmm(rows, 5, 5))

    def predict(x):
        if discrete:
            obs = hmm._quantize_sequence(x, book)
            scores = [hmm._score_discrete(obs, m) for m in models]
        else:
            scores = [hmm._score_continuous(x, m) for m in models]
        require(np.isfinite(scores).any() and not np.isnan(scores).any(), "Invalid HMM scores")
        return int(np.argmax(scores))

    arrays = [v for m in models for v in m.values()]
    return predict, arrays + ([book] if discrete else [])


def dtw(train, labels, library):
    index = dev.corpus.ExactDTW(library, np.pad(np.concatenate(train), ((0, 0), (0, 2))),
                                list(map(len, train)), labels)
    return (lambda x: index.predict(np.pad(x, ((0, 0), (0, 2))))), [index.frames, index.lengths, labels]


def measure(name, seed, engine, warmup, validation, accepted, truth):
    predict, arrays = engine
    predict(warmup)
    times, guesses = [], []
    for x in validation:
        start = perf_counter_ns()
        guesses.append(predict(x))
        times.append((perf_counter_ns()-start)/1e6)
    require(len(guesses) == len(accepted) and all(0 <= i < 10 for i in guesses), "Invalid output")
    _, metrics = dev.score(truth, accepted, guesses)
    return dict(name=name, seed=seed, parameters=0 if name == "dtw" else sum(x.size for x in arrays),
                model_bytes=sum(x.nbytes for x in arrays)+16*warmup.shape[1],
                median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)), **metrics)


def compare(train, labels, validation, accepted, truth, baseline):
    counts = np.bincount(labels, minlength=10).tolist()
    require(counts == baseline["train_accepted"] and len(accepted) == baseline["validation_accepted"]
            and tuple(baseline["labels"]) == LABELS, "T.6 cohort mismatch")
    mel, mfcc = [dev.normalize([p[i] for p in train], [p[i] for p in validation]) for i in range(2)]
    results = []

    def record(name, seed, engine, view):
        row = measure(name, seed, engine, view[0][0], view[1], accepted, truth)
        results.append(row)
        return row

    with dev.corpus.compiled_kernel() as library:
        record("dtw", None, dtw(mfcc[0], labels, library), mfcc)
    record("continuous", None, markov(mfcc[0], labels, None), mfcc)
    for seed in (17, 29, 47):
        record("discrete", seed, markov(mfcc[0], labels, seed), mfcc)
        order = dev.batches(len(train), seed)
        reference = next(t for t in baseline["trials"] if t["seed"] == seed)
        for name, view in (("mlp", mfcc), ("temporal", mel), ("cnn2d", mel),
                           ("transformer_log_mel", mel), ("transformer_mfcc", mfcc)):
            row = record(name, seed, neural(name, view[0], labels, seed, order), view)
            if name.startswith("transformer_"):
                prior = reference[name.removeprefix("transformer_")]
                require(row["confusion"] == prior["confusion"], "Transformer parity failed")
    return dict(labels=LABELS, train_accepted=counts, validation_accepted=len(accepted), results=results)


def run(models, plan, archive):
    baseline = json.loads(BASELINE.read_text())
    train, validation = dev.selection(plan, dev.corpus.metadata(models))
    waves = dev.corpus.validation_audio(archive, train+validation)
    x, kept = dev.extract(waves[:len(train)])
    y, accepted = dev.extract(waves[len(train):])
    labels = np.array([LABELS.index(row["label"]) for row in train])
    truth = np.array([LABELS.index(row["label"]) for row in validation])
    return compare(x, labels[kept], y, accepted, truth, baseline)
