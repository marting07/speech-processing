"""4.11: experimental, lagged innovation adaptation on frozen DP measurements."""
from dataclasses import dataclass

import numpy as np

from .formant_cuts import admissible, reset_masks
from .formant_history import intervals
from .smoothing_context import DT, variance

POLICIES = ("fixed", "R", "Q", "QR")


@dataclass(frozen=True)
class Tracks:
    # Shape (policy, time, formant), except fallback (policy, time).
    filtered: np.ndarray
    raw: np.ndarray
    final: np.ndarray
    fallback: np.ndarray
    process_scale: np.ndarray
    measurement_variance: np.ndarray
    innovation_z: np.ndarray


def _scales(energy, correlation):
    """Use separate residual histories, never another policy's estimates."""
    q = np.ones_like(energy)
    r = np.ones_like(energy)
    q[2:] = np.clip(1 + 4*correlation[2:], .25, 16.)
    r[1] = np.clip(energy[1], .25, 4.)
    r[3] = np.clip(energy[3]-np.maximum(correlation[3], 0.), .25, 4.)
    return q, r


def _run(y, bw, dt):
    # Independent 2x2 systems batched over policies and formants.
    f = np.array([[1., dt], [0., 1.]])
    g = np.array([dt*dt/2, dt])
    q0 = 4e9*g[:, None]*g
    r0 = variance(bw)
    shape = (len(POLICIES), 3)
    state = np.zeros((len(y), *shape, 2))
    state[0, ..., 0] = y[0]
    cov = np.zeros((*shape, 2, 2))
    cov[..., 0, 0], cov[..., 1, 1] = r0[0], 1e6
    energy, lag = np.ones(shape), np.zeros(shape)
    q, r = _scales(energy, lag)
    process = np.ones(state.shape[:-1])
    noise = np.empty_like(process)
    noise[0] = r0[0]
    z = np.full_like(process, np.nan)
    gains = []
    for t in range(1, len(y)):
        process[t] = q
        noise[t] = np.clip(r*r0[t], 100., 14400.)
        cross = cov @ f.T
        pred = f @ cross + q[..., None, None]*q0
        a, b, d = pred[..., 0, 0], pred[..., 0, 1], pred[..., 1, 1]
        det = a*d-b*b
        if not (det > 0).all():
            raise ArithmeticError("Invalid predicted covariance")
        inverse = np.stack((d, -b, -b, a), axis=-1).reshape(*shape, 2, 2)
        gains.append((cross @ inverse)/det[..., None, None])
        prior = state[t-1] @ f.T
        residual = y[t]-prior[..., 0]
        s = a+noise[t]
        gain = pred[..., :, 0]/s[..., None]
        state[t] = prior+gain*residual[..., None]
        cov = pred-gain[..., :, None]*pred[..., 0:1, :]
        cov = (cov+cov.swapaxes(-1, -2))/2

        z[t] = np.clip(residual/np.sqrt(s), -3., 3.)
        energy = .75*energy+.25*z[t]**2
        if t >= 2:
            lag = .75*lag+.25*z[t]*z[t-1]
        q, r = _scales(energy, lag)

    filtered = state[..., 0].copy()
    for t in range(len(y)-2, -1, -1):
        residual = state[t+1]-state[t] @ f.T
        state[t] += (gains[t] @ residual[..., None])[..., 0]
    if not np.isfinite(state).all():
        raise ArithmeticError("Nonfinite Kalman state")
    return filtered, state[..., 0], process, noise, z


def track(measured, bandwidth, dt=DT):
    """Run both passes on full valid intervals, resetting all histories at cuts."""
    hz, bw = np.asarray(measured, float), np.asarray(bandwidth, float)
    if hz.shape != bw.shape or hz.shape[1:] != (3,) or not 0 < dt < 1:
        raise ValueError("Expected aligned triples and a positive hop below one second")
    valid = admissible(hz) & np.isfinite(bw).all(1) & (bw > 0).all(1)
    cuts = reset_masks(hz, valid)["shared"][:, 0]
    arrays = [np.full((len(POLICIES), *hz.shape), np.nan) for _ in range(5)]
    for start, stop in intervals(valid, cuts):
        outputs = _run(hz[start:stop], bw[start:stop], dt)
        for dest, values in zip(arrays, outputs, strict=True):
            dest[:, start:stop] = values.swapaxes(0, 1)
    filtered, raw, process, noise, z = arrays
    fallback = valid & ~admissible(raw.reshape(-1, 3)).reshape(len(POLICIES), len(hz))
    final = np.where(fallback[..., None], hz, raw)
    return Tracks(filtered, raw, final, fallback, process, noise, z)
