"""4.8.4: inspect F2 memory without changing DP, Kalman parameters or cuts."""
from dataclasses import dataclass

import numpy as np

from .formant_cuts import admissible, compare, recombine
from .formant_tracking import _runs, _smooth_run
from .smoothing_context import DT, check, variance


@dataclass
class Pass:
    start: np.ndarray
    stop: np.ndarray
    prediction: np.ndarray
    innovation: np.ndarray
    s: np.ndarray
    gain: np.ndarray
    filtered: np.ndarray
    raw: np.ndarray


def forward(y, bw):
    """Position/velocity filter for one interval. A restart is not an innovation."""
    r = variance(bw)
    x = np.array([y[0], 0.])
    p = np.diag([r[0], 1e6])
    f = np.array([[1., DT], [0., 1.]])
    g = np.array([DT**2/2, DT])
    q = 4e9*np.outer(g, g)
    log = np.full((len(y), 5), np.nan)
    log[0, 4] = x[0]
    for i in range(1, len(y)):
        x = f @ x
        p = f @ p @ f.T+q
        s = p[0, 0]+r[i]
        k = p[:, 0]/s
        innovation = y[i]-x[0]
        log[i, :4] = x[0], innovation, s, k[0]
        x += k*innovation
        p -= np.outer(k, p[0])
        p = (p+p.T)/2
        log[i, 4] = x[0]
    return log


def intervals(valid, cuts):
    for first, stop in _runs(valid):
        start = first
        for end in (*list(np.flatnonzero(cuts[first:stop-1])+first+1), stop):
            yield start, end
            start = end


def replay(hz, bw, valid, path, shared=None):
    start = np.full(len(hz), -1)
    stop = start.copy()
    log = np.full((len(hz), 5), np.nan)
    raw = np.full_like(hz, np.nan) if shared is None else shared.raw.copy()
    for a, b in intervals(valid, path.resets[:, 1]):
        start[a:b], stop[a:b] = a, b
        log[a:b] = forward(hz[a:b, 1], bw[a:b, 1])
        segment = _smooth_run(hz[a:b], bw[a:b], DT)
        if shared is None:
            raw[a:b] = segment
        else:
            raw[a:b, 1] = segment[:, 1]
        check(log[b-1, 4], segment[-1, 1])
    result = recombine(hz, valid, raw, path.resets)
    if not (np.array_equal(result.final, path.final, equal_nan=True)
            and np.array_equal(result.fallback, path.fallback)):
        raise ArithmeticError("F2 replay mismatch")
    return Pass(start, stop, *log.T, raw)


def exposure(base, keep, i):
    if not 0 <= keep.start[i] <= base.start[i] <= i < base.stop[i] <= keep.stop[i]:
        raise ValueError("Missing or inconsistent F2 interval")
    past = keep.start[i] < base.start[i]
    future = keep.stop[i] > base.stop[i]
    return ("both" if future else "past") if past else ("future" if future else "none")


def components(base, keep, paths, i):
    delta = paths["spare_f2"].final[i, 1]-paths["shared"].final[i, 1]
    filtered = keep.filtered[i]-base.filtered[i]
    raw = keep.raw[i, 1]-base.raw[i, 1]
    backward = ((keep.raw[i, 1]-keep.filtered[i])-(base.raw[i, 1]-base.filtered[i]))
    guard = delta-raw
    check(filtered+backward+guard, delta)
    if keep.start[i] == base.start[i]:
        check(filtered, 0.)
    return dict(forward_delta=filtered, backward_delta=backward, guard_delta=guard, delta=delta)


@dataclass
class Join:
    edge: int
    start: int
    stop: int
    prediction: float
    innovation: float
    s: float
    gain: float
    filtered: float
    final: np.ndarray
    fallback: np.ndarray


def isolated(hz, bw, base, edge):
    """Join only the two adjoining F2 intervals. Keep raw F1/F3 before guarding."""
    a, b = base.start[edge-1], base.stop[edge]
    if not (0 <= a < edge < b and base.stop[edge-1] == base.start[edge] == edge):
        raise ValueError("Not a shared boundary")
    jump = abs(hz[edge]-hz[edge-1]) > 350.
    if not np.array_equal(jump, [False, False, True]):
        raise ValueError("Expected an exclusive F3 jump")
    point = forward(hz[a:edge+1, 1], bw[a:edge+1, 1])[-1]
    check(point[-1], _smooth_run(hz[a:edge+1], bw[a:edge+1], DT)[-1, 1])
    raw = base.raw[a:b].copy()
    raw[:, 1] = _smooth_run(hz[a:b], bw[a:b], DT)[:, 1]
    fallback = ~admissible(raw)
    raw[fallback] = hz[a:b][fallback]
    return Join(edge, a, b, *point, raw, fallback)


def diagnose(hz, bw):
    paths = compare(hz, bw)
    valid = np.isfinite(paths["shared"].final).all(axis=1)
    base = replay(hz, bw, valid, paths["shared"])
    keep = replay(hz, bw, valid, paths["spare_f2"], base)
    edges = np.flatnonzero(paths["shared"].resets[:, 1] & ~paths["spare_f2"].resets[:, 1])+1
    joins = [isolated(hz, bw, base, edge) for edge in edges]
    return paths, base, keep, joins
