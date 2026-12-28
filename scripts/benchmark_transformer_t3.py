"""Closed T.3 synthetic validation; no files, recordings, model training or labels."""
import json
from math import cos, fsum, sin, sqrt

import numpy as np

from experiments.transformer_multihead import multi_head_attention, sinusoidal_positions
from scripts.benchmark_transformer_t2 import _error, _normalize, features, reference, signals


def scalar(item, matrices, heads, positional, causal):
    """Independent unpadded positions, per-head scalar projections and output mixing."""
    n, width = item.shape
    depth = width//heads
    x = item.copy()
    if positional:
        for p in range(n):
            for j in range(width):
                angle = p / (10000**(2*(j//2)/width))
                x[p, j] += (cos if j % 2 else sin)(angle)
    values, weights = [], []
    for h in range(heads):
        columns = slice(h*depth, (h+1)*depth)
        y, a = reference(x, [w[:, columns] for w in matrices[:3]], causal)
        values.append(y.tolist())
        weights.append(a)
    columns = matrices[3].T.tolist()
    output = []
    for t in range(n):
        row = [v for head in values for v in head[t]]
        output.append([fsum(a*b for a, b in zip(row, col, strict=True)) for col in columns])
    return np.array(output), np.array(weights)


def evaluate(items, matrices, heads, positional, causal):
    lengths = [len(item) for item in items]
    t = np.arange(max(lengths))
    valid = t[None, :] < np.array(lengths)[:, None]
    x = np.zeros((*valid.shape, matrices[0].shape[0]))
    x[valid] = np.concatenate(items)
    if positional:
        x += sinusoidal_positions(valid, x.shape[-1])
    output, weights = multi_head_attention(x, *matrices, valid, heads=heads, causal=causal)
    allowed = valid[:, :, None] & valid[:, None, :]
    if causal:
        allowed &= t[:, None] >= t[None, :]
    if (np.any(weights < 0) or np.any(weights.swapaxes(1, 2)[~valid])
            or np.any(weights * ~allowed[:, None]) or np.any(output[~valid])):
        raise AssertionError("Forbidden attention mass or padded output")
    errors = dict(row_sum=_error(weights.sum(axis=-1), valid[:, None, :].astype(float)),
                  weights=0., output=0.)
    for i, item in enumerate(items):
        n = len(item)
        y, a = scalar(item, matrices, heads, positional, causal)
        errors["weights"] = max(errors["weights"], _error(weights[i, :, :n, :n], a))
        errors["output"] = max(errors["output"], _error(output[i, :n], y))
    if errors["row_sum"] > 1e-12 or max(errors.values()) > 1e-10:
        raise AssertionError(errors)
    return dict(heads=heads, positional=positional, causal=causal, lengths=lengths, errors=errors)


def run():
    reports = []
    width = 16
    for seed in (17, 29, 47):
        rng = np.random.Generator(np.random.PCG64(seed))
        pairs = [features(x) for x in signals(rng)]
        for index, name in enumerate(("log_mel", "mfcc")):
            size = pairs[0][index].shape[-1]
            projection = rng.standard_normal((size, width))/sqrt(size)
            items = [_normalize(pair[index]) @ projection for pair in pairs]
            matrices = tuple(rng.standard_normal((width, width))/sqrt(width) for _ in range(4))
            for heads in (1, 2, 4):
                for positions in (False, True):
                    for causal in (False, True):
                        result = evaluate(items, matrices, heads, positions, causal)
                        reports.append(dict(seed=seed, features=name, **result))
    worst = {k: max(r["errors"][k] for r in reports) for k in reports[0]["errors"]}
    return dict(batches=reports, worst=worst, sequences=sum(len(r["lengths"]) for r in reports))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, sort_keys=True))
