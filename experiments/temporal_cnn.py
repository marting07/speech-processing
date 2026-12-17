"""NumPy-only inference kernel for the optional isolated-digit CNN."""
from dataclasses import dataclass

import numpy as np


def batch_windows(items, mean, std, width=5, chunks=3):
    """Pad only for batching. Pool valid positions into ordered time bins."""
    rows = [np.asarray(x, dtype=mean.dtype) for x in items]
    if not rows or any(x.ndim != 2 or x.shape[1] != len(mean) or len(x) < chunks
                       or not np.isfinite(x).all() for x in rows):
        raise ValueError("Expected finite feature matrices with enough frames for pooling")
    n = max(map(len, rows))
    windows = np.zeros((len(rows),n,width * len(mean)), dtype=mean.dtype)
    pool = np.zeros((len(rows),chunks,n), dtype=mean.dtype)
    for i,x in enumerate(rows):
        radius = width // 2
        x = np.pad((x-mean)/std, ((radius,radius),(0,0)))
        w = np.lib.stride_tricks.sliding_window_view(x,width,axis=0).transpose(0,2,1)
        length = len(w)
        windows[i,:length] = w.reshape(length,-1)
        for k,idx in enumerate(np.array_split(np.arange(length),chunks)):
            pool[i,k,idx] = 1/len(idx)
    return windows,pool


def forward(params, windows, pool):
    weight, bias, out_w, out_b = params
    hidden = windows @ weight + bias
    activations = np.maximum(hidden,0)
    pooled = (pool @ activations).reshape(len(windows),-1)
    return pooled @ out_w + out_b, hidden, pooled


@dataclass(frozen=True)
class TemporalCNN:
    mean: np.ndarray
    std: np.ndarray
    params: tuple[np.ndarray, ...]
    width: int
    chunks: int

    def logits(self, rows):
        return forward(self.params, *batch_windows(rows, self.mean, self.std, self.width, self.chunks))[0]

    def __call__(self, rows):
        return self.logits(rows).argmax(axis=1)
