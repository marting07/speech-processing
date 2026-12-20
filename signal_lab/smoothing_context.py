"""4.8.2: endpoint-checked diagnostics of the frozen Kalman smoother."""
from dataclasses import dataclass
from math import comb

import numpy as np

from .formant_tracking import _smooth_run, smooth
from .formant_tradeoffs import pattern
from .multiorder import MIN_GAP
from .vowel_space import HOP, FS

DT = HOP/FS
EPS = 1e-8
BLOCKS = ("past_hz", "past_r", "future_hz", "future_r", "left_extent", "right_extent")


def check(a, b):
    if not np.allclose(a, b, atol=EPS, rtol=0):
        raise ArithmeticError("Frozen smoothing mismatch")


def variance(bw):
    return np.clip((bw/5.)**2, 100., 14400.)


def forward(hz, bw):
    """Independent covariance recursion; no backward correction."""
    transition = np.array([[1., DT], [0., 1.]])
    g = np.array([DT**2/2, DT])
    q = 4e9*np.outer(g, g)
    result = []
    for obs, noise in zip(hz.T, variance(bw).T, strict=True):
        x = np.array([obs[0], 0.])
        cov = np.diag([noise[0], 1e6])
        for y, r in zip(obs[1:], noise[1:], strict=True):
            x = transition @ x
            cov = transition @ cov @ transition.T+q
            gain = cov[:, 0]/(cov[0, 0]+r)
            x += gain*(y-x[0])
            cov -= np.outer(gain, cov[0])
            cov = (cov+cov.T)/2
        result.append(x[0])
    return np.array(result)


def guard(value, center):
    if (not np.isfinite(value).all() or (np.diff(value) < MIN_GAP).any()
            or value[0] < 100 or value[2] > 3750):
        return center
    return value


def boundary(hz, j):
    """Reason for the boundary immediately before j, or none."""
    if j == 0 or j == len(hz):
        return "edge"
    pair = hz[j-1:j+1]
    if not np.isfinite(pair).all():
        return "gap"
    return pattern(abs(pair[1]-pair[0]) > 350.)


@dataclass(frozen=True)
class Segment:
    hz: np.ndarray
    bw: np.ndarray
    start: int
    stop: int
    left: str
    right: str


def segment(hz, bw, i):
    if not (0 <= i < len(hz) and np.isfinite(hz[i]).all()):
        raise ValueError("Missing center")
    start, stop = i, i+1
    while boundary(hz, start) == "none":
        start -= 1
    while boundary(hz, stop) == "none":
        stop += 1
    return Segment(hz, bw, start, stop, boundary(hz, start), boundary(hz, stop))


def widths(trace, pools):
    bw = np.full_like(trace.measured, np.nan)
    for j, pool in enumerate(pools):
        if pool is not None:
            pick = trace.path[j]
            if (pick < 0).any():
                raise ValueError("Missing DP pick")
            check(pool.hz[pick], trace.measured[j])
            bw[j] = pool.bw[pick]
    if not np.array_equal(smooth(trace.measured, bw, DT), trace.final, equal_nan=True):
        raise ArithmeticError("Reconstructed bandwidth or mask mismatch")
    return bw


def hybrid(a, b, i, mask):
    """Use selected original extensions and swap interior blocks only."""
    lo, hi = max(a.start, b.start), min(a.stop, b.stop)
    left = b if mask & 16 else a
    right = b if mask & 32 else a
    start, stop = left.start, right.stop
    arrays = []
    for k, name in enumerate(("hz", "bw")):
        past = b if mask & (1 << k) else a
        future = b if mask & (4 << k) else a
        arrays.append(np.concatenate((getattr(left, name)[start:lo],
                                      getattr(past, name)[lo:i], getattr(a, name)[i:i+1],
                                      getattr(future, name)[i+1:hi], getattr(right, name)[hi:stop])))
    return _smooth_run(*arrays, DT)[i-start]


def shapley(values):
    """Average marginal changes using the number of permutations per subset."""
    n = len(BLOCKS)
    if values.shape != (1 << n, 3) or not np.isfinite(values).all():
        raise ValueError("Expected a complete six-block grid")
    parts = np.zeros((n, 3))
    for k in range(n):
        bit = 1 << k
        for mask in range(1 << n):
            if not mask & bit:
                weight = 1/(n*comb(n-1, mask.bit_count()))
                parts[k] += weight*(values[mask | bit]-values[mask])
    check(parts.sum(axis=0), values[-1]-values[0])
    return parts


def analyze(a, b, i, final):
    if not (max(a.start, b.start) <= i < min(a.stop, b.stop)):
        raise ValueError("Center outside shared interval")
    if not (np.array_equal(a.hz[i], b.hz[i]) and np.array_equal(a.bw[i], b.bw[i])):
        raise ValueError("Different central observations")
    lo, hi = max(a.start, b.start), min(a.stop, b.stop)
    filtered, raw, shared = [], [], []
    for s in (a, b):
        prefix = slice(s.start, i+1)
        f = forward(s.hz[prefix], s.bw[prefix])
        check(f, _smooth_run(s.hz[prefix], s.bw[prefix], DT)[-1])
        filtered.append(f)
        raw.append(_smooth_run(s.hz[s.start:s.stop], s.bw[s.start:s.stop], DT)[i-s.start])
        shared.append(smooth(s.hz[lo:hi], s.bw[lo:hi], DT)[i-lo])
    raw, filtered = np.array(raw), np.array(filtered)
    check([guard(x, a.hz[i]) for x in raw], final)
    # Skip repeated evaluations of identical blocks (e.g. equal boundaries).
    active = 16*int(a.start != b.start)+32*int(a.stop != b.stop)
    for side, window in enumerate((slice(lo, i), slice(i+1, hi))):
        for k, name in enumerate(("hz", "bw")):
            if not np.array_equal(getattr(a, name)[window], getattr(b, name)[window]):
                active |= 1 << (2*side+k)
    cache = {m: hybrid(a, b, i, m) for m in range(64) if (m & active) == m}
    values = np.array([cache[m & active] for m in range(64)])
    check(values[[0, -1]], raw)
    parts = shapley(values)
    delta = final[1]-final[0]
    effects = dict(zip(BLOCKS, parts, strict=True))
    effects["guard"] = (final[1]-raw[1])-(final[0]-raw[0])
    effects["forward"] = filtered[1]-filtered[0]
    effects["backward"] = (raw[1]-filtered[1])-(raw[0]-filtered[0])
    check(effects["forward"]+effects["backward"]+effects["guard"], delta)
    check(parts.sum(axis=0)+effects["guard"], delta)
    return filtered, np.array(shared), effects
