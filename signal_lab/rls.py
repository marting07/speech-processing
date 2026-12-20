"""6.5: causal exponentially weighted recursive least squares cancellation."""
from math import isfinite

import numpy as np

from .lms import Output, TAPS

FORGETTING = .9995
RIDGE = 10.


class RLS:
    """One stream per instance, including the inverse correlation matrix."""

    def __init__(self):
        self.weights = np.zeros(TAPS)
        self.history = np.zeros(TAPS)
        self.inverse = np.eye(TAPS)/RIDGE
        self.min_denominator = float("inf")

    def process(self, primary, reference):
        d, x = np.asarray(primary), np.asarray(reference)
        if (d.ndim != 1 or not d.size or x.shape != d.shape
                or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (d, x))):
            raise ValueError("Expected two finite real mono channels of equal nonzero length.")
        # A failed update must not partially advance the stream.
        w, u, p = self.weights.copy(), self.history.copy(), self.inverse.copy()
        minimum = self.min_denominator
        prediction, error = np.empty(d.size), np.empty(d.size)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for i, sample in enumerate(x):
                u[1:] = u[:-1]
                u[0] = sample
                prediction[i] = w @ u
                error[i] = d[i]-prediction[i]
                v = p @ u
                denominator = FORGETTING + u @ v
                if not isfinite(denominator) or denominator <= 0:
                    raise ArithmeticError("Invalid RLS denominator.")
                minimum = min(minimum, denominator)
                w += (error[i]/denominator)*v
                # Form v v^T before dividing to preserve symmetry in floating point.
                p -= (v[:, None]*v)/denominator
                p /= FORGETTING
        if not all(np.isfinite(a).all() for a in (w, u, p, prediction, error)):
            raise ArithmeticError("Nonfinite RLS state or output.")
        self.weights, self.history, self.inverse = w, u, p
        self.min_denominator = minimum
        return Output(error, prediction)
