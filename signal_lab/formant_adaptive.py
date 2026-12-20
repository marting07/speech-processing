"""4.6: experimental context-limited and acoustic-weighted formant paths."""
from dataclasses import dataclass

import numpy as np

from .formant_tracking import _runs, smooth
from .multiorder import _pools
from .pole_models import fit_bank, prepare
from .vocal_tract import FS

VARIANTS = ("A", "B", "C")
RADIUS = 2


@dataclass(frozen=True)
class Trajectory:
    measured: np.ndarray
    smoothed: np.ndarray


@dataclass(frozen=True)
class AdaptiveTracks:
    times: np.ndarray
    weights: np.ndarray
    variants: dict[str, Trajectory]


def acoustic_weights(magnitude):
    """One multiplier per edge. Zero-energy spectra cannot support continuity."""
    mag = np.asarray(magnitude, dtype=float)
    if mag.ndim != 2 or mag.shape[1] < 2 or not np.isfinite(mag).all() or (mag < 0).any():
        raise ValueError("Expected finite, nonnegative one-sided magnitudes")
    power = mag**2
    power[:, 1:-1] *= 2
    energy = power.sum(axis=1)
    shape = np.divide(power, energy[:, None], out=np.zeros_like(power),
                      where=energy[:, None] > 0)
    tv = .5*abs(np.diff(shape, axis=0)).sum(axis=1)
    total = energy[:-1]+energy[1:]
    change = np.divide(abs(np.diff(energy)), total, out=np.zeros_like(total), where=total > 0)
    supported = (energy[:-1] > 0) & (energy[1:] > 0)
    return np.where(supported, np.clip(1.-.5*(tv+change), 0., 1.), 0.)


def path(block, weights):
    """Minimum-cost path in a gap-free window, with a scalar weight per edge."""
    weights = np.asarray(weights, dtype=float)
    if (not block or weights.shape != (len(block)-1,) or not np.isfinite(weights).all()
            or (weights < 0).any() or (weights > 1).any() or any(p is None for p in block)):
        raise ValueError("Expected continuous frames and one weight in [0,1] per edge")
    parents = []
    for i, frame in enumerate(block):
        local = frame.consensus[frame.triples, np.arange(3)].sum(axis=1)
        if not i:
            cost = local
            continue
        weight = weights[i-1]
        prev = block[i-1]
        # The largest possible saving on this edge is 3 formants * 3 * weight.
        keep = np.flatnonzero(cost <= cost.min()+9*weight)
        old = prev.triples[keep]
        jumps = weight*np.minimum(abs(prev.hz[:, None]-frame.hz[None, :])/150., 3.)
        scores = np.broadcast_to(cost[keep, None], (len(keep), len(local))).copy()
        for k in range(3):
            scores += jumps[old[:, k, None], frame.triples[None, :, k]]
        winner = scores.argmin(axis=0)
        parents.append(keep[winner])
        cost = local + scores[winner, np.arange(len(local))]
    state = cost.argmin()
    picks = np.empty((len(block), 3), dtype=int)
    for i in reversed(range(len(block))):
        picks[i] = block[i].triples[state]
        if i:
            state = parents[i-1][state]
    return picks


def solve(block, weights, dt):
    picks = path(block, weights)
    hz = np.array([p.hz[j] for p, j in zip(block, picks, strict=True)])
    bw = np.array([p.bw[j] for p, j in zip(block, picks, strict=True)])
    return Trajectory(hz, smooth(hz, bw, dt))


def estimate(pools, weights, dt):
    """B sees the run. A and C see only their own centered window, including RTS."""
    if len(weights) != max(0, len(pools)-1):
        raise ValueError("Inconsistent frame and edge counts")
    shape = (len(pools), 3)
    result = {key: Trajectory(np.full(shape, np.nan), np.full(shape, np.nan))
              for key in VARIANTS}
    unit = np.ones(len(weights))
    for start, stop in _runs([p is not None for p in pools]):
        full = solve(pools[start:stop], weights[start:stop-1], dt)
        result["B"].measured[start:stop] = full.measured
        result["B"].smoothed[start:stop] = full.smoothed
        for t in range(start, stop):
            lo, hi = max(t-RADIUS, start), min(t+RADIUS+1, stop)
            for key, edges in (("A", unit), ("C", weights)):
                window = solve(pools[lo:hi], edges[lo:hi-1], dt)
                result[key].measured[t] = window.measured[t-lo]
                result[key].smoothed[t] = window.smoothed[t-lo]
    return result


def track(samples, fs=FS):
    """Infer from audio alone, on the fixed 4.5 benchmark grid."""
    panel = prepare(samples, fs)
    pools = _pools(panel, fit_bank(panel, "Burg"))
    weights = acoustic_weights(panel.magnitude)
    return AdaptiveTracks(panel.times, weights, estimate(pools, weights, panel.dt))
