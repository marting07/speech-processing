"""6.3: causal two-input least mean squares noise cancellation."""
from dataclasses import dataclass

import numpy as np

TAPS = 12
STEP = .001


@dataclass(frozen=True)
class Output:
    samples: np.ndarray
    prediction: np.ndarray


class LMS:
    """One stream per instance. The reference is synchronous, not a noise profile."""

    def __init__(self):
        self.weights = np.zeros(TAPS)
        self.history = np.zeros(TAPS)

    def process(self, primary, reference):
        """Predict the interference from the current and preceding reference samples."""
        d, x = np.asarray(primary), np.asarray(reference)
        if (d.ndim != 1 or not d.size or x.shape != d.shape
                or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (d, x))):
            raise ValueError("Expected two finite real mono channels of equal nonzero length.")
        # Commit state only after a whole valid block, including numerical checks.
        w = self.weights.copy()
        history = self.history.copy()
        prediction = np.empty(d.size)
        error = np.empty(d.size)
        with np.errstate(over="raise", invalid="raise"):
            for i, sample in enumerate(x):
                history[1:] = history[:-1]
                history[0] = sample
                prediction[i] = w @ history
                error[i] = d[i] - prediction[i]
                w += (STEP*error[i])*history
        if not all(np.isfinite(a).all() for a in (w, history, prediction, error)):
            raise ArithmeticError("Nonfinite LMS state or output.")
        self.weights, self.history = w, history
        return Output(error, prediction)
