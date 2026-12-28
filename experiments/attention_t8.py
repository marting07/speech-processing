"""Read-only T.8 attention diagnostics. Labels are used only after inference."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments import transformer_development as dev
from experiments.frozen_digits_67 import LABELS, require

DOCS = Path(__file__).resolve().parents[1]/"docs/recognition"
BASELINE = "582c42e77027eb989041a8e77fb75da8ac2f8addcb90a75be6ababe0662c4113"
METRICS = ("concentration", "distance_ms", "early", "middle", "late")


def trace(model, frames):
    x, mask = dev.pack([frames])
    logits, _, cache = model._forward(x, mask, retain=True)
    expected, _ = model.forward(x, mask)
    error = float(np.max(np.abs(logits-expected)))
    require(error <= 1e-10, "Changed instrumented logits")
    # T.4 retains each head's softmax for backpropagation. No gradients needed.
    weights = np.stack([block[4][0] for block in cache[2]])
    require(weights.shape == (model.layers, model.heads, len(frames), len(frames)),
            "Unexpected attention layout")
    return int(logits.argmax()), weights, error


def describe(weights):
    """Return (layer, head, metric) averages and received mass per key."""
    a = np.asarray(weights, dtype=float)
    require(a.ndim == 4 and a.size and a.shape[-1] == a.shape[-2]
            and np.isfinite(a).all() and np.all(a >= 0)
            and np.allclose(a.sum(axis=-1), 1., rtol=0, atol=1e-10), "Invalid attention")
    n = a.shape[-1]
    positions = np.arange(n)
    received = a.mean(axis=-2)
    entropy = -(a*np.log(a, where=a > 0, out=np.zeros_like(a))).sum(axis=-1)
    concentration = (1-entropy.mean(axis=-1)/np.log(n) if n > 1
                     else np.full(a.shape[:2], np.nan))
    distance = np.abs(positions[:, None]-positions)*10.
    mean_distance = (a*distance).sum(axis=-1).mean(axis=-1)
    region = ((positions+.5)*3/n).astype(int)
    masses = [received[..., region == i].sum(axis=-1) for i in range(3)]
    return np.stack([concentration, mean_distance, *masses], axis=-1), received


@dataclass
class Session:
    model: dev.WordEncoder
    items: list
    mel: list
    truth: np.ndarray
    guesses: np.ndarray


def evaluate(model, items, accepted, truth, reference):
    guesses = dev.predict(model, items)
    correct, scores = dev.score(truth, accepted, guesses)
    require(scores["confusion"] == reference, "T.6 confusion mismatch")
    records = []
    worst = 0.
    for item, expected in zip(items, guesses, strict=True):
        prediction, weights, error = trace(model, item)
        require(prediction == expected, "Single and batch decisions differ")
        values, _ = describe(weights)
        require(np.isfinite(values).all(), "Undefined metric in development cohort")
        records.append(values)
        worst = max(worst, error)
    groups = {}
    for name, mask in (("correct", correct[accepted]), ("wrong", ~correct[accepted])):
        count = int(mask.sum())
        groups[name] = dict(count=count, means=np.mean(np.stack(records)[mask], axis=0).tolist()
                            if count else None)
    return dict(**scores, groups=groups, max_logit_error=worst), guesses


def train(items, labels, seed):
    model = dev.WordEncoder(items[0].shape[1], 10, seed=seed)
    optimizer = dev.Adam(model.params)
    for batch in dev.batches(len(items), seed):
        x, valid = dev.pack([items[i] for i in batch])
        _, gradients, _ = model.loss_and_gradients(x, valid, labels[batch])
        optimizer.step(gradients)
    require(optimizer.steps == 400, "Changed training budget")
    return model


def run(models, selection, archive, *, interactive=False):
    payload = (DOCS/"transformer_t6_results.json").read_bytes()
    require(sha256(payload).hexdigest() == BASELINE, "Changed T.6 reference")
    reference = json.loads(payload)
    rows, validation = dev.selection(selection, dev.corpus.metadata(models))
    waves = dev.corpus.validation_audio(archive, rows+validation)
    x, kept = dev.extract(waves[:len(rows)])
    y, accepted = dev.extract(waves[len(rows):])
    del waves
    labels = np.array([LABELS.index(r["label"]) for r in rows])[kept]
    truth = np.array([LABELS.index(r["label"]) for r in validation])
    require(np.bincount(labels, minlength=10).tolist() == reference["train_accepted"]
            and len(accepted) == reference["validation_accepted"], "Changed cohort")
    trials, sessions = [], {}
    mel = [pair[0] for pair in y]
    for i, name in enumerate(("log_mel", "mfcc")):
        items, queries = dev.normalize([pair[i] for pair in x], [pair[i] for pair in y])
        for baseline in reference["trials"]:
            seed = baseline["seed"]
            model = train(items, labels, seed)
            summary, guesses = evaluate(model, queries, accepted, truth, baseline[name]["confusion"])
            trials.append(dict(features=name, seed=seed, **summary))
            if interactive:
                sessions[name, seed] = Session(model, queries, mel, truth[accepted], guesses)
    return dict(labels=LABELS, metrics=METRICS, trials=trials), sessions
