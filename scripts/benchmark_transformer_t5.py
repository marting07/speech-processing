"""Synthetic T.5 checks; no model serialization or corpus input."""
import json
from math import log

import numpy as np

from experiments.transformer_adam import Adam
from experiments.transformer_encoder import WordEncoder
from scripts.benchmark_transformer_t2 import _normalize, features


def coordinate_check():
    model = WordEncoder(3, 3, width=4, heads=2, hidden=5, seed=73)
    x = np.random.Generator(np.random.PCG64(73)).standard_normal((2, 4, 3))
    valid = np.array([[True, False, True, True], [False, True, False, False]])
    labels = [2, 0]
    loss, gradients, dx = model.loss_and_gradients(x, valid, labels)
    if np.any(dx[~valid]) or gradients.keys() != model.params.keys():
        raise AssertionError("Incomplete or unmasked derivatives")

    def objective():
        logits, _ = model.forward(x, valid)
        return np.logaddexp.reduce(logits-logits[[0, 1], labels, None], axis=1).mean()

    if not np.isclose(objective(), loss, atol=1e-12, rtol=0):
        raise AssertionError("Cross entropy mismatch")
    report = {}
    h = 1e-5
    for name, tensor in {**model.params, "frames": x}.items():
        expected = dx if name == "frames" else gradients[name]
        worst = 0.
        for index in np.ndindex(tensor.shape):
            original = tensor[index]
            try:
                tensor[index] = original+h
                upper = objective()
                tensor[index] = original-h
                lower = objective()
            finally:
                tensor[index] = original
            error = float(abs(expected[index]-(upper-lower)/(2*h)))
            if not error <= 1e-7:
                raise AssertionError((name, index, error))
            worst = max(worst, error)
        report[name] = dict(coordinates=tensor.size, max_error=worst)
    return report


def tones():
    t = np.arange(1200)/8000
    return [features(.5*np.sin(2*np.pi*(250+300*j)*t)) for j in range(10)]


def overfit(x, seed):
    valid = np.ones(x.shape[:2], dtype=bool)
    labels = np.arange(len(x))
    model = WordEncoder(x.shape[-1], 10, seed=seed)
    initial = model.params.copy()  # Adam replaces arrays, never mutates the old values.
    optimizer = Adam(model.params)
    curve = []
    for step in range(201):
        loss, gradients, _ = model.loss_and_gradients(x, valid, labels)
        if step in (0, 1, 10, 50, 100, 200):
            logits, _ = model.forward(x, valid)
            correct = int(np.sum(logits.argmax(axis=1) == labels))
            curve.append(dict(step=step, loss=loss, correct=correct))
        if step < 200:
            optimizer.step(gradients)
    for block in range(model.layers):
        if not any(np.any(model.params[k] != v) for k, v in initial.items()
                   if k.startswith(f"block{block}.")):
            raise AssertionError("Frozen block")
    if correct != 10 or not loss <= .05 or loss >= curve[0]["loss"]:
        raise AssertionError((seed, curve))
    duplicate = np.repeat(x[:1], 2, axis=0)
    logits, _ = model.forward(duplicate, valid[:2])
    conflict, _, _ = model.loss_and_gradients(duplicate, valid[:2], [0, 1])
    if not np.array_equal(logits[0], logits[1]) or conflict < log(2)-1e-12:
        raise AssertionError("Contradictory labels control failed")
    return dict(seed=seed, curve=curve, conflict_loss=conflict)


def run():
    coordinates = coordinate_check()
    pairs = tones()
    trials = []
    for i, name in enumerate(("log_mel", "mfcc")):
        x = np.stack([_normalize(pair[i]) for pair in pairs])
        for seed in (17, 29, 47):
            trials.append(dict(features=name, **overfit(x, seed)))
    return dict(coordinates=coordinates, trials=trials)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, sort_keys=True))
