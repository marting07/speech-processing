"""4.4.1: decompose frozen E scores before consulting any timing references."""
from math import isclose
from statistics import fmean

import numpy as np

from .adaptive_vowels import choose, compression
from .pitch import _curves
from .vowel_regression import candidates, frames, margin


def quality_terms(grid):
    """Split 1-q into periodicity deficit and periodicity-weighted change."""
    deficit = fmean(1-r["p"] for r in grid.values())
    change = fmean(r["p"]*r["change"] for r in grid.values())
    q = 1-deficit-change
    return dict(q=q, deficit=deficit, change=change, alpha=1-.75*min(1., max(0., q)))


def trace(samples, decision):
    x = np.asarray(samples, dtype=float)
    grid, _ = candidates(x)
    if not grid and decision is None:
        return {}, {}
    scores = compression(grid, x) if grid else {}
    if not scores or choose(scores) != decision:
        raise ValueError("Inconsistent frozen E decision")
    terms = quality_terms(grid)
    f = frames(x)
    weights = ((f*f).mean(axis=1))**terms["alpha"]
    p = _curves(f, 100)[0][:, 16:].max(axis=1)
    first = min(grid)
    for c, row in grid.items():
        start = (c-35)//10
        w = weights[start:start+5]
        level = float(w.mean())
        periodic = float(w @ p[start:start+5]/w.sum())
        priority = 2**((first-c)/100)
        if not isclose(level*periodic*priority, scores[c], rel_tol=1e-12):
            raise ValueError("Cannot reproduce E score")
        row["factors"]["E"] = (level, periodic, priority, scores[c])
    return grid, terms


def contrast(grid, bounds):
    """Best outside minus best inside under E. Keep both centers fixed across rules."""
    lo, hi = bounds
    order = sorted(grid, key=lambda c: (-grid[c]["factors"]["E"][-1], c))
    inside = [c for c in order if lo <= c < hi]
    outside = [c for c in order if not lo <= c < hi]
    if not inside or not outside:
        raise ValueError("Need eligible centers on both sides of the reference")
    i, o = inside[0], outside[0]
    row = dict(eligible=len(order), interior=len(inside), inside_ms=i, outside_ms=o,
               inside_rank=order.index(i)+1, outside_rank=order.index(o)+1,
               shift_ms=o-i, boundary_ms=o-(lo if o < lo else hi),
               overlap_ms=max(0, min(hi, o+35)-max(lo, o-35)),
               p_in=grid[i]["p"], p_out=grid[o]["p"],
               change_in=grid[i]["change"], change_out=grid[o]["change"])
    for method in ("B", "B2", "B3", "E"):
        for name, value in margin(grid, method, o, i).items():
            row[f"{method}_{name}"] = value
    return row
