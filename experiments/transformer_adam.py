"""Adam for the float64 parameter dictionary of the isolated-word encoder."""
from math import isfinite

import numpy as np


def _check(array, shape):
    if (not isinstance(array, np.ndarray) or array.dtype != np.float64
            or array.shape != shape or not array.size or not np.isfinite(array).all()):
        raise ValueError("Expected a finite float64 tensor of the original shape")


class Adam:
    def __init__(self, params, *, rate=.003, beta1=.9, beta2=.999, epsilon=1e-8):
        if not all(type(v) in (float, int) and isfinite(v) for v in (rate, beta1, beta2, epsilon)):
            raise ValueError("Non-finite or non-numeric Adam setting")
        if not (rate > 0 and epsilon > 0 and 0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("Invalid Adam settings")
        if not params:
            raise ValueError("Empty parameter dictionary")
        self.params = params
        self.rate, self.beta1, self.beta2, self.epsilon = rate, beta1, beta2, epsilon
        self.steps = 0
        self.m, self.v = {}, {}
        for name, value in params.items():
            _check(value, np.shape(value))
            self.m[name] = np.zeros_like(value)
            self.v[name] = np.zeros_like(value)

    def step(self, gradients):
        if not self.params.keys() == gradients.keys() == self.m.keys():
            raise ValueError("Parameter and gradient names must match")
        t = self.steps + 1
        a, b = self.beta1, self.beta2
        first, second, updated = {}, {}, {}
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for name, weight in self.params.items():
                g = gradients[name]
                shape = self.m[name].shape
                _check(weight, shape)
                _check(g, shape)
                first[name] = a*self.m[name] + (1-a)*g
                second[name] = b*self.v[name] + (1-b)*np.square(g)
                mean = first[name]/(1-a**t)
                variance = second[name]/(1-b**t)
                updated[name] = weight - self.rate*mean/(np.sqrt(variance)+self.epsilon)
                _check(updated[name], shape)
        # Commit only after validating the entire step. The dictionary keeps its identity.
        self.params.update(updated)
        self.m, self.v, self.steps = first, second, t
