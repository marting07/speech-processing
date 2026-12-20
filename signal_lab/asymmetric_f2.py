"""4.8.5: F2 with continuous forward filtering and gated backward smoothing."""
import numpy as np

from .formant_cuts import admissible, recombine, reset_masks
from .formant_history import intervals
from .formant_tracking import _smooth_run
from .smoothing_context import DT, check, variance


def smooth_f2(y, bw, barriers):
    """One forward interval. barriers[t] blocks the correction from t+1 to t."""
    n = len(y)
    if not n or len(bw) != n or len(barriers) != n-1:
        raise ValueError("Expected one bandwidth per observation and one flag per edge")
    f = np.array([[1., DT], [0., 1.]])
    g = np.array([DT*DT/2, DT])
    q = 4e9*np.outer(g, g)
    r = variance(bw)
    state = np.zeros((n, 2))
    state[0, 0] = y[0]
    cov = np.diag([r[0], 1e6])
    gains = np.zeros((n-1, 2, 2))
    for t in range(1, n):
        cross = cov @ f.T
        pred = f @ cross + q
        a, b, d = pred[0, 0], pred[0, 1], pred[1, 1]
        if not barriers[t-1]:
            gains[t-1] = cross @ np.array([[d, -b], [-b, a]])/(a*d-b*b)
        prior = f @ state[t-1]
        k = pred[:, 0]/(a+r[t])
        state[t] = prior+k*(y[t]-prior[0])
        cov = pred-np.outer(k, pred[0])
        cov = (cov+cov.T)/2
    filtered = state[:, 0].copy()
    for t in range(n-2, -1, -1):
        if not barriers[t]:
            state[t] += gains[t] @ (state[t+1]-f @ state[t])
    return filtered, state[:, 0]


def asymmetric(hz, bw):
    """Return the guarded trajectory, raw smoother and filtered F2 for auditing."""
    hz, bw = np.asarray(hz, float), np.asarray(bw, float)
    if hz.shape != bw.shape or hz.shape[1:] != (3,):
        raise ValueError("Expected aligned frequency and bandwidth triples")
    valid = admissible(hz) & np.isfinite(bw).all(axis=1) & (bw > 0).all(axis=1)
    masks = reset_masks(hz, valid)
    forward = masks["spare_f2"]
    barriers = masks["shared"][:, 1]
    raw = np.full_like(hz, np.nan)
    filtered = np.full(len(hz), np.nan)
    for a, b in intervals(valid, barriers):
        raw[a:b] = _smooth_run(hz[a:b], bw[a:b], DT)
    for a, b in intervals(valid, forward[:, 1]):
        filtered[a:b], raw[a:b, 1] = smooth_f2(hz[a:b, 1], bw[a:b, 1], barriers[a:b-1])
    return recombine(hz, valid, raw, forward), raw, filtered


def validated(trace):
    """Independent oracle: freeze each shared block at the end of its prefix."""
    hz, bw, paths, base, keep, _ = trace
    result, raw, filtered = asymmetric(hz, bw)
    valid = np.isfinite(paths["shared"].final).all(axis=1)
    if not np.array_equal(admissible(result.final), valid):
        raise ArithmeticError("Changed coverage or invalid triple")
    check(filtered[valid], keep.filtered[valid])
    expected = base.raw.copy()
    for a, b in intervals(valid, paths["shared"].resets[:, 1]):
        start = keep.start[a]
        expected[a:b, 1] = _smooth_run(hz[start:b], bw[start:b], DT)[a-start:, 1]
    oracle = recombine(hz, valid, expected, result.resets)
    check(raw[valid], expected[valid])
    check(result.final[valid], oracle.final[valid])
    if not np.array_equal(result.fallback, oracle.fallback):
        raise ArithmeticError("Different guard decisions")
    for name, same in (("shared", keep.start == base.start), ("spare_f2", keep.stop == base.stop)):
        check(result.final[valid & same], paths[name].final[valid & same])
    return result
