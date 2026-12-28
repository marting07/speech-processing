"""Small T.7 controls. Shared affine/ReLU readout and manual gradients."""
from math import sqrt

import numpy as np

from experiments.temporal_cnn import batch_windows
from experiments.transformer_encoder import _cross_entropy
from speech_processing.recognition.ann import feature_matrix_to_vector


class Control:
    def __init__(self, kind, seed):
        self.kind = kind
        inputs, hidden, outputs = {
            "mlp": (26, 64, 64), "temporal": (216, 64, 320), "cnn2d": (25, 8, 280)
        }[kind]
        rng = np.random.default_rng(seed)
        self.params = dict(w=rng.standard_normal((inputs, hidden))/sqrt(inputs),
                           b=np.zeros(hidden), out=rng.standard_normal((outputs, 10))/sqrt(outputs),
                           bias=np.zeros(10))

    def patches(self, items):
        if self.kind == "mlp":
            x = np.stack([feature_matrix_to_vector(item) for item in items])
            return x[:, None, None, :], np.ones((len(items), 1, 1))
        width = 9 if self.kind == "temporal" else 5
        windows, pool = batch_windows(items, np.zeros(24), np.ones(24), width, 5)
        if self.kind == "temporal":
            return windows[:, :, None, :], pool
        # (batch,time,5,24) -> seven shared frequency locations per center.
        rows = windows.reshape(*windows.shape[:2], 5, 24)
        patches = np.lib.stride_tricks.sliding_window_view(rows, 5, axis=-1)
        return patches[:, :, :, ::3].swapaxes(2, 3).reshape(*rows.shape[:2], 7, 25), pool

    def forward(self, items):
        p = self.params
        x, pool = self.patches(items)
        hidden = np.maximum(x @ p["w"] + p["b"], 0.)
        pooled = (pool @ hidden.reshape(*x.shape[:2], -1)).reshape(len(x), -1)
        return pooled @ p["out"] + p["bias"], (x, pool, hidden, pooled)

    def loss_and_gradients(self, items, labels):
        logits, (x, pool, hidden, pooled) = self.forward(items)
        loss, dy = _cross_entropy(logits, labels)
        dp = (dy @ self.params["out"].T).reshape(*pool.shape[:2], -1)
        dh = (pool.swapaxes(1, 2) @ dp).reshape(hidden.shape) * (hidden > 0)
        flat = dh.reshape(-1, dh.shape[-1])
        return loss, dict(w=x.reshape(-1, x.shape[-1]).T @ flat, b=flat.sum(axis=0),
                          out=pooled.T @ dy, bias=dy.sum(axis=0))
