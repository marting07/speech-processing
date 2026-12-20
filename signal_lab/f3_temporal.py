"""4.10.3: temporal F3 bandwidth substitutions on a frozen, shared DP interval."""
from itertools import permutations

import numpy as np

from .formant_cuts import admissible
from .formant_tracking import _smooth_run
from .smoothing_context import DT

BLOCKS = ("past", "center", "future")
STAGES = ("forward", "backward", "final")
MASKS = range(8)


def widths(burg, adaptive, center):
    """Rows 0..7 use E in blocks selected by bits 1, 2, 4, for either receiver."""
    b, e = np.asarray(burg), np.asarray(adaptive)
    if (b.ndim != 1 or b.shape != e.shape or not 0 <= center < len(b)
            or not all(np.isfinite(x).all() and (x > 0).all() for x in (b, e))):
        raise ValueError("Expected positive aligned widths and a shared center")
    indices = np.arange(len(b))
    bits = np.where(indices < center, 1, np.where(indices == center, 2, 4))
    return np.where(np.arange(8)[:, None] & bits, e, b)


def replay(hz, bw, burg, adaptive, center):
    """Keep F1, F2 and their guard in the original simultaneous three-channel run."""
    grid = widths(burg, adaptive, center)
    if (hz.shape != (grid.shape[1], 3) or bw.shape != hz.shape
            or not admissible(hz).all() or (abs(np.diff(hz, axis=0)) > 350).any()
            or not (np.isfinite(bw) & (bw > 0)).all()):
        raise ValueError("Invalid shared interval or internal cut")
    values = np.empty((8, 3))
    fallback = np.zeros(8, dtype=bool)
    trial = bw.copy()
    cache = {}
    for mask, sequence in enumerate(grid):
        trial[:, 2] = sequence
        key = sequence.tobytes()
        if key not in cache:
            # The last output of the prefix has no backward correction.
            filtered = _smooth_run(hz[:center+1], trial[:center+1], DT)[-1, 2]
            raw = _smooth_run(hz, trial, DT)[center]
            unsafe = not admissible(raw[None, :])[0]
            final = hz[center, 2] if unsafe else raw[2]
            cache[key] = (filtered, raw[2], final), unsafe
        values[mask], fallback[mask] = cache[key]
    if not np.isfinite(values).all() or not np.array_equal(values[:4, 0], values[4:, 0]):
        raise ArithmeticError("Invalid result or future affected forward pass")
    for bit, empty in ((1, center == 0), (4, center == len(hz)-1)):
        if empty and not np.array_equal(values, values[np.arange(8) ^ bit]):
            raise ArithmeticError("Empty block changed a result")
    return values, fallback


def contributions(values):
    """Average marginal changes over all six orders, with masks along axis zero."""
    v = np.asarray(values, dtype=float)
    if not v.ndim or v.shape[0] != 8 or not np.isfinite(v).all():
        raise ValueError("Expected all eight finite mask outcomes")
    effects = np.zeros((3, *v.shape[1:]))
    for order in permutations(range(3)):
        mask = 0
        for j in order:
            nxt = mask | (1 << j)
            effects[j] += v[nxt]-v[mask]
            mask = nxt
    effects /= 6
    if not np.allclose(effects.sum(axis=0), v[7]-v[0], atol=1e-8, rtol=0):
        raise ArithmeticError("Effects do not sum to the endpoint change")
    return effects
