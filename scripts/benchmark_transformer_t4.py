"""Synthetic T.4 validation. No recordings, optimizer, fitted parameters or file I/O."""
import json

import numpy as np

from experiments.transformer_encoder import WordEncoder
from scripts.benchmark_transformer_t2 import _error, _normalize, features, signals


def directional_check():
    rng = np.random.Generator(np.random.PCG64(73))
    model = WordEncoder(3, 3, width=4, heads=2, hidden=5, seed=73)
    x = rng.standard_normal((2, 4, 3))
    valid = np.array([[True, False, True, True], [False, True, False, False]])
    labels = [2, 0]
    _, grads, dx = model.loss_and_gradients(x, valid, labels)
    if grads.keys() != model.params.keys():
        raise AssertionError("Incomplete gradient dictionary")
    step = 1e-5
    errors = {}

    def objective():
        # Independent stable scalar loss expression for the numerical derivative.
        logits, _ = model.forward(x, valid)
        scores = logits-logits[np.arange(len(x)), labels][:, None]
        return float(np.logaddexp.reduce(scores, axis=1).mean())

    for name, tensor in {**model.params, "frames": x}.items():
        direction = rng.standard_normal(tensor.shape)
        direction /= np.sqrt(np.sum(direction**2))
        derivative = dx if name == "frames" else grads[name]
        expected = float(np.sum(direction*derivative))
        original = tensor.copy()
        try:
            tensor[:] = original+step*direction
            upper = objective()
            tensor[:] = original-step*direction
            lower = objective()
        finally:
            tensor[:] = original
        error = abs(expected-(upper-lower)/(2*step))
        if not np.isfinite(error) or error > 1e-7:
            raise AssertionError((name, error))
        errors[name] = error
    return errors


def evaluate(items, seed):
    lengths = [len(row) for row in items]
    model = WordEncoder(items[0].shape[1], 10, seed=seed)
    valid = np.arange(max(lengths))[None, :] < np.array(lengths)[:, None]
    x = np.zeros((*valid.shape, items[0].shape[1]))
    x[valid] = np.concatenate(items)
    labels = np.arange(len(items))
    logits, frames = model.forward(x, valid)
    loss, grads, dx = model.loss_and_gradients(x, valid, labels)
    if np.any(dx[~valid]) or np.any(frames[~valid]) or grads.keys() != model.params.keys():
        raise AssertionError("Mask or gradient coverage failed")
    accumulated = {k: np.zeros_like(v) for k, v in model.params.items()}
    individual_loss = 0.
    errors = dict(logits=0., frames=0., inputs=0.)
    for i, item in enumerate(items):
        n = len(item)
        mask = np.ones((1, n), dtype=bool)
        single, encoded = model.forward(item[None], mask)
        value, params, inputs = model.loss_and_gradients(item[None], mask, [i])
        errors["logits"] = max(errors["logits"], _error(single[0], logits[i]))
        errors["frames"] = max(errors["frames"], _error(encoded[0], frames[i, :n]))
        errors["inputs"] = max(errors["inputs"], _error(inputs[0]/len(items), dx[i, :n]))
        individual_loss += value/len(items)
        for name in accumulated:
            accumulated[name] += params[name]/len(items)
    errors["loss"] = abs(individual_loss-loss)
    errors["parameters"] = max(_error(grads[k], v) for k, v in accumulated.items())
    if max(errors.values()) > 1e-10:
        raise AssertionError(errors)
    return dict(seed=seed, lengths=lengths, errors=errors,
                parameters=sum(v.size for v in model.params.values()))


def run():
    reports = []
    for seed in (17, 29, 47):
        pairs = [features(x) for x in signals(np.random.Generator(np.random.PCG64(seed)))]
        for i, name in enumerate(("log_mel", "mfcc")):
            items = [_normalize(pair[i]) for pair in pairs]
            reports.append(dict(features=name, **evaluate(items, seed)))
    worst = {k: max(row["errors"][k] for row in reports) for k in reports[0]["errors"]}
    return dict(batches=reports, worst=worst, directional=directional_check())


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, sort_keys=True))
