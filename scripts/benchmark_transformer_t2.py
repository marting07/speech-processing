"""Fixed T.1 synthetic validation. No files, recordings, training or labels."""
import json
from math import exp, fsum, sqrt

import numpy as np

from experiments.transformer_attention import self_attention
from signal_lab.transforms import dct, fft, mel_bank, window


def signals(rng):
    t = np.arange(5200)/8000
    yield np.zeros(240)
    yield np.sin(2*np.pi*440*t[:1840])
    sweep = t[:3280]
    yield np.sin(2*np.pi*(200*sweep+1500*sweep**2/.41))
    yield rng.standard_normal(4240)
    noise = rng.standard_normal(2401)
    yield np.concatenate((noise[1:]-noise[:-1], np.sin(2*np.pi*220*t[:2800])))


def features(samples):
    x = samples.copy()
    x[1:] -= .97*samples[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(x, 240)[::80]
    padded = np.zeros((len(frames), 256))
    padded[:, :240] = frames*window("Hamming", 240)
    power = np.abs(fft(padded)[:, :129])**2/256
    log_mel = np.log(np.maximum(power @ mel_bank(256, 8000, 24).T, 1e-12))
    return log_mel, dct(log_mel)[:, :13]


def _normalize(x):
    centered = x-x.mean(axis=1, keepdims=True)
    scale = x.std(axis=1, keepdims=True)
    return np.divide(centered, scale, out=np.zeros_like(x),
                     where=np.ptp(x, axis=1, keepdims=True) > 0)


def reference(x, matrices, causal):
    """Scalar oracle on one unpadded sequence, including all three projections."""
    def dot(a, b):
        return fsum(u*v for u, v in zip(a, b, strict=True))

    def project(matrix):
        columns = matrix.T.tolist()
        return [[dot(row, column) for column in columns] for row in x.tolist()]

    q, k, v = map(project, matrices)
    weights = np.zeros((len(q), len(k)))
    output = np.zeros((len(q), len(v[0])))
    for i, query in enumerate(q):
        end = i+1 if causal else len(k)
        scores = [dot(query, key)/sqrt(len(query)) for key in k[:end]]
        largest = max(scores)
        terms = [exp(score-largest) for score in scores]
        partition = fsum(terms)
        row = [term/partition for term in terms]
        weights[i, :end] = row
        output[i] = [dot(row, col) for col in zip(*v[:end])]
    return output, weights


def _error(a, b):
    return float(np.max(np.abs(a-b)))


def evaluate(items, matrices, causal):
    lengths = [len(x) for x in items]
    t = np.arange(max(lengths))
    mask = t[None, :] < np.array(lengths)[:, None]
    x = np.zeros((*mask.shape, items[0].shape[-1]))
    x[mask] = np.concatenate(items)
    y, weights = self_attention(x, *matrices, mask, causal=causal)
    allowed = mask[:, :, None] & mask[:, None, :]
    if causal:
        allowed &= t[:, None] >= t[None, :]
    if np.any(weights[~allowed]) or np.any(y[~mask]) or np.any(weights < 0):
        raise AssertionError("Invalid attention mass")
    errors = dict(row_sum=_error(weights.sum(axis=-1), mask.astype(float)),
                  weights=0., output=0., batch=0.)
    for i, item in enumerate(items):
        n = len(item)
        ref_y, ref_w = reference(item, matrices, causal)
        alone_y, alone_w = self_attention(item[None], *matrices, mask[i:i+1, :n], causal=causal)
        yi, wi = y[i, :n], weights[i, :n, :n]
        errors["weights"] = max(errors["weights"], _error(wi, ref_w))
        errors["output"] = max(errors["output"], _error(yi, ref_y))
        errors["batch"] = max(errors["batch"], _error(yi, alone_y[0]), _error(wi, alone_w[0]))
    if errors["row_sum"] > 1e-12 or max(errors.values()) > 1e-10:
        raise AssertionError(errors)
    return dict(lengths=lengths, errors=errors)


def run():
    reports = []
    for seed in (17, 29, 47):
        rng = np.random.Generator(np.random.PCG64(seed))
        pairs = [features(x) for x in signals(rng)]
        for index, name in enumerate(("log_mel", "mfcc")):
            items = [_normalize(pair[index]) for pair in pairs]
            width = items[0].shape[1]
            matrices = tuple(rng.standard_normal((width, d))/sqrt(width) for d in (8, 8, 6))
            for causal in (False, True):
                reports.append(dict(seed=seed, features=name, causal=causal,
                                    **evaluate(items, matrices, causal)))
    worst = {key: max(r["errors"][key] for r in reports) for key in reports[0]["errors"]}
    return dict(batches=reports, worst=worst, sequences=sum(len(r["lengths"]) for r in reports))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, sort_keys=True))
