"""4.5: offline joint formant assignment and constant-velocity smoothing."""
from dataclasses import dataclass

import numpy as np

from .multiorder import MIN_GAP, _pools, follow
from .pole_models import fit_bank, prepare
from .vocal_tract import FS


@dataclass(frozen=True)
class Tracks:
    times: np.ndarray
    magnitude: np.ndarray
    candidates: tuple
    measured: np.ndarray
    orders: np.ndarray
    bandwidth: np.ndarray
    smoothed: np.ndarray
    local: np.ndarray
    fusion: np.ndarray


def _runs(present):
    edges = np.flatnonzero(np.diff(np.r_[False, present, False]))
    yield from edges.reshape(-1, 2)


def best_path(pools):
    """Exact min-sum recurrence over ordered triples, with stable tie breaking."""
    out = [None]*len(pools)
    for start, stop in _runs([p is not None for p in pools]):
        parents = []
        for i in range(start, stop):
            frame = pools[i]
            local = frame.consensus[frame.triples, np.arange(3)].sum(axis=1)
            if i == start:
                cost = local
                continue
            prev = pools[i-1]
            # The transition is at most 3*3; larger deficits cannot win any column.
            keep = np.flatnonzero(cost <= cost.min()+9.)
            old = prev.triples[keep]
            jumps = np.minimum(abs(prev.hz[:, None]-frame.hz[None, :])/150., 3.)
            scores = np.broadcast_to(cost[keep, None], (len(keep), len(local))).copy()
            for k in range(3):
                scores += jumps[old[:, k, None], frame.triples[None, :, k]]
            winner = scores.argmin(axis=0)
            parents.append(keep[winner])
            cost = local + scores[winner, np.arange(len(local))]
        state = cost.argmin()
        for i in range(stop-1, start-1, -1):
            out[i] = pools[i].triples[state]
            if i > start:
                state = parents[i-start-1][state]
    return out


def _smooth_run(hz, bw, dt):
    """Three parallel 2x2 Kalman filters, then a fixed-interval backward pass."""
    transition = np.array([[1., dt], [0., 1.]])
    g = np.array([dt*dt/2, dt])
    q = 4e9*g[:, None]*g
    r = np.clip((bw/5.)**2, 100., 14400.)
    state = np.zeros((len(hz), 3, 2))
    state[0, :, 0] = hz[0]
    cov = np.zeros((3, 2, 2))
    cov[:, 0, 0], cov[:, 1, 1] = r[0], 1e6
    gains = []
    for t in range(1, len(hz)):
        cross = cov @ transition.T
        pred = transition @ cross + q
        # Backward gain P F' (F P F' + Q)^-1, explicit symmetric 2x2 inverse.
        a, b, d = pred[:, 0, 0], pred[:, 0, 1], pred[:, 1, 1]
        inverse = np.stack((d, -b, -b, a), axis=1).reshape(3, 2, 2)
        gains.append((cross @ inverse)/(a*d-b*b)[:, None, None])
        prior = state[t-1] @ transition.T
        gain = pred[:, :, 0]/(a+r[t])[:, None]
        state[t] = prior + gain*(hz[t]-prior[:, 0])[:, None]
        cov = pred - gain[:, :, None]*pred[:, 0:1, :]
        cov = (cov+cov.transpose(0, 2, 1))/2
    for t in range(len(hz)-2, -1, -1):
        residual = state[t+1]-state[t] @ transition.T
        state[t] += (gains[t] @ residual[:, :, None])[:, :, 0]
    return state[:, :, 0]


def smooth(hz, bandwidth, dt):
    hz, bandwidth = np.asarray(hz, float), np.asarray(bandwidth, float)
    if hz.shape != bandwidth.shape or hz.shape[1:] != (3,) or not 0 < dt < 1:
        raise ValueError("Expected aligned formant triples and a positive hop in seconds")
    valid = (np.isfinite(hz).all(1) & np.isfinite(bandwidth).all(1)
             & (bandwidth > 0).all(1) & (np.diff(hz, axis=1) >= MIN_GAP).all(1)
             & (hz[:, 0] >= 100) & (hz[:, 2] <= 3750))
    out = np.full_like(hz, np.nan)
    for start, stop in _runs(valid):
        cuts = np.flatnonzero((abs(np.diff(hz[start:stop], axis=0)) > 350).any(1))
        left = start
        for right in [*(start+cuts+1), stop]:
            out[left:right] = _smooth_run(hz[left:right], bandwidth[left:right], dt)
            left = right
    unsafe = (~np.isfinite(out).all(1) | (np.diff(out, axis=1) < MIN_GAP).any(1)
              | (out[:, 0] < 100) | (out[:, 2] > 3750))
    out[unsafe & valid] = hz[unsafe & valid]
    return out


def track(samples, fs=FS, frame_ms=30, hop_ms=10):
    """Only audio and framing enter; all four trajectories use identical poles."""
    panel = prepare(samples, fs, frame_ms, hop_ms)
    pools = _pools(panel, fit_bank(panel, "Burg"))
    measured = np.full((len(pools), 3), np.nan)
    bandwidth = np.full_like(measured, np.nan)
    orders = np.zeros(measured.shape, dtype=int)
    for i, pick in enumerate(best_path(pools)):
        if pick is not None:
            frame = pools[i]
            measured[i] = frame.hz[pick]
            bandwidth[i] = frame.bw[pick]
            orders[i] = frame.order[pick]
    local = follow(panel, pools, "Consensus").measured
    fusion = follow(panel, pools, "Fusion").states[:, :3]
    candidates = tuple(p.hz if p is not None else np.empty(0) for p in pools)
    return Tracks(panel.times, panel.magnitude, candidates, measured, orders, bandwidth,
                  smooth(measured, bandwidth, panel.dt), local, fusion)
