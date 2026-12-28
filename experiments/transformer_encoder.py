"""T.4 isolated-word encoder and analytical derivatives. No optimizer or data I/O."""
from math import sqrt

import numpy as np

from experiments.transformer_attention import _check_mask, _finite, _real
from experiments.transformer_multihead import multi_head_attention, sinusoidal_positions


def _outer(x, dy):
    """Sum outer products over corresponding batch and time positions."""
    return x.reshape(-1, x.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])


def _norm(x, scale, bias):
    centered = x-x.mean(axis=-1, keepdims=True)
    inverse = 1/np.sqrt((centered**2).mean(axis=-1, keepdims=True)+1e-5)
    z = centered*inverse
    return z*scale+bias, (z, inverse, scale)


def _norm_backward(dy, cache, grads, prefix):
    z, inverse, scale = cache
    grads[prefix+"scale"] = (dy*z).sum(axis=(0, 1))
    grads[prefix+"bias"] = dy.sum(axis=(0, 1))
    dz = dy*scale
    return inverse*(dz-dz.mean(axis=-1, keepdims=True)-z*(dz*z).mean(axis=-1, keepdims=True))


def _attention_backward(dy, x, weights, matrices, grads, prefix):
    batch, time, width = x.shape
    heads = weights.shape[1]
    depth = width//heads

    def split(a):
        return a.reshape(batch, time, heads, depth).swapaxes(1, 2)

    def join(a):
        return a.swapaxes(1, 2).reshape(batch, time, width)

    # Recompute projected heads instead of retaining a second copy of the T.3 internals.
    q, k, v = (split(x @ w) for w in matrices[:3])
    grads[prefix+"o"] = _outer(join(weights @ v), dy)
    dz = split(dy @ matrices[3].T)
    da = dz @ v.swapaxes(-2, -1)
    # Softmax Jacobian-vector product. Masked entries stay exactly zero.
    ds = weights*(da-(weights*da).sum(axis=-1, keepdims=True))/sqrt(depth)
    derivatives = (ds @ k, ds.swapaxes(-2, -1) @ q, weights.swapaxes(-2, -1) @ dz)
    dx = np.zeros_like(x)
    for key, w, derivative in zip("qkv", matrices[:3], derivatives, strict=True):
        d = join(derivative)
        grads[prefix+key] = _outer(x, d)
        dx += d @ w.T
    return dx


def _cross_entropy(logits, labels):
    labels = np.asarray(labels)
    batch, classes = logits.shape
    if (labels.shape != (batch,) or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= classes)):
        raise ValueError("Expected one integer class index per sequence")
    target = np.arange(batch), labels
    shifted = logits-logits.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    partition = exponential.sum(axis=1)
    loss = (np.log(partition)-shifted[target]).mean()
    derivative = exponential/partition[:, None]
    derivative[target] -= 1
    return float(_finite(loss)), derivative/batch


class WordEncoder:
    """Pre-norm transformer. Parameters are explicit; no update on forward or backward."""

    def __init__(self, features, classes, *, width=16, heads=4, hidden=32, layers=2, seed=17):
        if (any(type(n) is not int or n < 1 for n in (features, classes, width, heads, hidden, layers))
                or width % heads or width < 2 or classes < 2):
            raise ValueError("Invalid dimensions or head count")
        self.heads = heads
        self.layers = layers
        rng = np.random.Generator(np.random.PCG64(seed))
        p = self.params = {}

        def matrix(name, rows, cols):
            p[name] = rng.standard_normal((rows, cols))/sqrt(rows)

        def norm(name):
            p[name+"scale"] = np.ones(width)
            p[name+"bias"] = np.zeros(width)

        matrix("input", features, width)
        for i in range(layers):
            key = f"block{i}."
            norm(key+"ln1.")
            for name in "qkvo":
                matrix(key+name, width, width)
            norm(key+"ln2.")
            matrix(key+"up", width, hidden)
            p[key+"b1"] = np.zeros(hidden)
            matrix(key+"down", hidden, width)
            p[key+"b2"] = np.zeros(width)
        norm("final.")
        matrix("classifier", width, classes)
        p["bias"] = np.zeros(classes)

    def _forward(self, inputs, valid, *, retain):
        p = self.params
        for value in p.values():
            _finite(value)
        inputs = _real(inputs, 3)
        valid = _check_mask(valid, inputs.shape[:2], False)
        if inputs.shape[-1] != p["input"].shape[0]:
            raise ValueError("Unexpected acoustic feature width")
        mask = valid[..., None]
        raw = np.where(mask, inputs, 0.)
        x = raw @ p["input"] + sinusoidal_positions(valid, p["input"].shape[1])
        blocks = []
        for i in range(self.layers):
            key = f"block{i}."
            a, ln1 = _norm(x, p[key+"ln1.scale"], p[key+"ln1.bias"])
            matrices = tuple(p[key+k] for k in "qkvo")
            attention, weights = multi_head_attention(a, *matrices, valid, heads=self.heads)
            u = x+attention
            b, ln2 = _norm(u, p[key+"ln2.scale"], p[key+"ln2.bias"])
            hidden = np.tanh(b @ p[key+"up"]+p[key+"b1"])
            x = np.where(mask, u+hidden @ p[key+"down"]+p[key+"b2"], 0.)
            if retain:
                blocks.append((key, a, ln1, matrices, weights, b, ln2, hidden))
        frames, final = _norm(x, p["final.scale"], p["final.bias"])
        frames = np.where(mask, frames, 0.)
        count = valid.sum(axis=1, keepdims=True)
        pooled = frames.sum(axis=1)/count
        logits = _finite(pooled @ p["classifier"]+p["bias"])
        return logits, frames, (raw, mask, blocks, final, pooled, count)

    def forward(self, inputs, valid):
        """Return word logits (B,C) and final normalized frame embeddings (B,T,D)."""
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            logits, frames, _ = self._forward(inputs, valid, retain=False)
        return logits, frames

    def loss_and_gradients(self, inputs, valid, labels):
        """Mean cross entropy, named parameter gradients and input gradient."""
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            logits, _, cache = self._forward(inputs, valid, retain=True)
            loss, dy = _cross_entropy(logits, labels)
            grads, dx = self._backward(dy, cache)
            for value in grads.values():
                _finite(value)
            return loss, grads, _finite(dx)

    def _backward(self, dy, cache):
        raw, mask, blocks, final, pooled, count = cache
        p = self.params
        grads = {"classifier": pooled.T @ dy, "bias": dy.sum(axis=0)}
        dp = dy @ p["classifier"].T
        dx = _norm_backward(mask*(dp/count)[:, None, :], final, grads, "final.")
        for key, a, ln1, matrices, weights, b, ln2, hidden in reversed(blocks):
            grads[key+"down"] = _outer(hidden, dx)
            grads[key+"b2"] = dx.sum(axis=(0, 1))
            dh = (dx @ p[key+"down"].T)*(1-hidden**2)
            grads[key+"up"] = _outer(b, dh)
            grads[key+"b1"] = dh.sum(axis=(0, 1))
            # Both residual shortcuts contribute their incoming derivative unchanged.
            du = dx+_norm_backward(dh @ p[key+"up"].T, ln2, grads, key+"ln2.")
            da = _attention_backward(du, a, weights, matrices, grads, key)
            dx = du+_norm_backward(da, ln1, grads, key+"ln1.")
        grads["input"] = _outer(raw, dx)
        return grads, dx @ p["input"].T
