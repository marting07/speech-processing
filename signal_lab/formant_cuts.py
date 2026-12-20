"""4.8.3: vary reset boundaries only, keeping frozen DP and Kalman equations."""
from dataclasses import dataclass

import numpy as np

from .formant_tracking import _runs, _smooth_run
from .multiorder import MIN_GAP
from .smoothing_context import DT

POLICIES = ("shared", "independent", "spare_f2")


@dataclass(frozen=True)
class Trajectory:
    final: np.ndarray
    fallback: np.ndarray
    resets: np.ndarray  # edge t -> t+1, excluding gaps


def admissible(hz):
    return (np.isfinite(hz).all(axis=1) & (np.diff(hz, axis=1) >= MIN_GAP).all(axis=1)
            & (hz[:, 0] >= 100) & (hz[:, 2] <= 3750))


def reset_masks(hz, valid):
    adjacent = valid[1:] & valid[:-1]
    jumps = (abs(np.diff(hz, axis=0)) > 350.) & adjacent[:, None]
    shared = np.repeat(jumps.any(axis=1)[:, None], 3, axis=1)
    control = shared.copy()
    control[:, 1] = jumps[:, :2].any(axis=1)
    return dict(shared=shared, independent=jumps, spare_f2=control)


def recombine(hz, valid, raw, resets):
    fallback = valid & ~admissible(raw)
    result = raw.copy()
    result[fallback] = hz[fallback]
    return Trajectory(result, fallback, resets)


def compare(hz, bw):
    """Reuse identical intervals; channels of the frozen solver are independent."""
    hz, bw = np.asarray(hz, float), np.asarray(bw, float)
    if hz.shape != bw.shape or hz.shape[1:] != (3,):
        raise ValueError("Expected aligned frequency and bandwidth triples")
    valid = admissible(hz) & np.isfinite(bw).all(axis=1) & (bw > 0).all(axis=1)
    masks = reset_masks(hz, valid)
    raw = {p: np.full_like(hz, np.nan) for p in POLICIES}
    for start, stop in _runs(valid):
        cache = {}
        for policy, resets in masks.items():
            for k in range(3):
                left = start
                edges = np.flatnonzero(resets[start:stop-1, k])+start+1
                for right in (*edges, stop):
                    if (left, right) not in cache:
                        cache[left, right] = _smooth_run(hz[left:right], bw[left:right], DT)
                    raw[policy][left:right, k] = cache[left, right][:, k]
                    left = right
    if not np.array_equal(raw["shared"][:, ::2], raw["spare_f2"][:, ::2], equal_nan=True):
        raise ArithmeticError("Control changed raw F1 or F3")
    results = {}
    for p in POLICIES:
        result = recombine(hz, valid, raw[p], masks[p])
        if not np.array_equal(admissible(result.final), valid):
            raise ArithmeticError("Invalid recombined trajectory")
        results[p] = result
    return results
