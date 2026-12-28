"""Single-head temporal self-attention for isolated-word experiments (T.2)."""
from math import sqrt

import numpy as np


def _real(array, rank):
    array = np.asarray(array)
    if array.ndim != rank or not array.size or array.dtype.kind not in "fiu":
        raise ValueError(f"Expected a nonempty rank-{rank} real array")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("Non-finite attention input")
    return array


def _check_mask(valid, shape, causal):
    valid = np.asarray(valid)
    if valid.shape != shape or valid.dtype.kind != "b" or type(causal) is not bool:
        raise ValueError("Expected a boolean (batch, time) mask and boolean causal flag")
    if not valid.any(axis=1).all():
        raise ValueError("Each sequence needs at least one valid frame")
    return valid


def _finite(x):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite attention computation")
    return x


def _attend(q, k, v, valid, causal):
    allowed = valid[:, :, None] & valid[:, None, :]
    if causal:
        t = np.arange(q.shape[1])
        allowed &= t[:, None] >= t[None, :]

    # Discard excluded logits before normalizing. A padded query has no
    # valid keys; use a neutral maximum and never divide that row by zero.
    logits = q @ k.swapaxes(1, 2)
    logits[~allowed] = 0
    _finite(logits)
    logits /= sqrt(q.shape[-1])
    logits[~allowed] = -np.inf
    maximum = np.max(logits, axis=-1, keepdims=True)
    maximum[~valid] = 0
    with np.errstate(under="ignore", over="ignore"):
        weights = np.exp(logits-maximum)
    denominator = weights.sum(axis=-1, keepdims=True)
    np.divide(weights, denominator, out=weights, where=valid[:, :, None])
    return _finite(weights @ v), weights


def scaled_dot_product(q, k, v, valid, *, causal=False):
    """Return (B,T,v) values and (B,T,T) weights for aligned time grids."""
    q, k, v = (_real(a, 3) for a in (q, k, v))
    if q.shape != k.shape or q.shape[:2] != v.shape[:2]:
        raise ValueError("Incompatible query, key or value shape")
    valid = _check_mask(valid, q.shape[:2], causal)
    with np.errstate(over="ignore", invalid="ignore"):
        return _attend(*(np.where(valid[:, :, None], a, 0.) for a in (q, k, v)), valid, causal)


def self_attention(x, wq, wk, wv, valid, *, causal=False):
    """Project frame sequences and return output and weights. True means valid."""
    x = _real(x, 3)
    wq, wk, wv = (_real(a, 2) for a in (wq, wk, wv))
    if wq.shape != wk.shape or x.shape[-1] != wq.shape[0] or x.shape[-1] != wv.shape[0]:
        raise ValueError("Incompatible projection shape")
    valid = _check_mask(valid, x.shape[:2], causal)
    # Zero padding before projection so even extreme finite padding is inert.
    x = np.where(valid[:, :, None], x, 0.)
    with np.errstate(over="ignore", invalid="ignore"):
        q, k, v = (_finite(x @ w) for w in (wq, wk, wv))
        return _attend(q, k, v, valid, causal)
