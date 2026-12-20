"""6.4: causal, regularized normalized least mean squares cancellation."""
from math import isfinite

import numpy as np

from .lms import Output, TAPS

STEP = .012
EPSILON = 1e-6


class NLMS:
    """One state per stream. Normalize the update, not the output waveform."""

    def __init__(self):
        self.weights = np.zeros(TAPS)
        self.history = np.zeros(TAPS)

    def process(self, primary, reference):
        d, x = np.asarray(primary), np.asarray(reference)
        if (d.ndim != 1 or not d.size or x.shape != d.shape
                or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (d, x))):
            raise ValueError("Expected two finite real mono channels of equal nonzero length.")
        # A failed block must not leave a partially advanced stream.
        w, u = self.weights.copy(), self.history.copy()
        prediction, error = np.empty(d.size), np.empty(d.size)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for i, sample in enumerate(x):
                u[1:] = u[:-1]
                u[0] = sample
                prediction[i] = w @ u
                error[i] = d[i]-prediction[i]
                energy = u @ u
                if not isfinite(energy):
                    raise ArithmeticError("Reference energy overflow.")
                rate = STEP/(EPSILON + energy)
                w += (rate*error[i])*u
        if not all(np.isfinite(a).all() for a in (w, u, prediction, error)):
            raise ArithmeticError("Nonfinite NLMS state or output.")
        self.weights, self.history = w, u
        return Output(error, prediction)
