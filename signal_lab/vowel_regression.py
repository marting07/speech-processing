"""4.3.9: diagnostic features only. Never feed annotations into window selection."""
from math import isclose, log10

import numpy as np

from .pitch import _curves
from .uno_adaptive import check_baseline, localize, spectral_change
from .uno_compression import compare, scores
from .vowel_space import FRAME, FS, HOP

MS = FS // 1000


def frames(x):
    raw = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    return raw - raw.mean(axis=1, keepdims=True)


def transition(x, bounds):
    """Use only complete, non-straddling frames for the pre/nucleus comparison."""
    lo, hi = (v*MS for v in bounds)
    if not 0 <= lo < hi <= len(x):
        raise ValueError("Invalid reference")
    result = {"duration_ms": (hi-lo)//MS, "inner_change": None,
              "pre_p": None, "inner_p": None, "onset_change": None}
    if hi-lo >= FRAME:
        inside = frames(x[lo:hi])
        if len(inside) > 1:
            result["inner_change"] = float(spectral_change(inside).mean())
        if lo >= FRAME:
            pair = np.vstack((frames(x[lo-FRAME:lo]), inside[:1]))
            p = _curves(pair, 100)[0][:, 16:].max(axis=1)
            result.update(pre_p=float(p[0]), inner_p=float(p[1]),
                          onset_change=float(spectral_change(pair)[0]))
    return result


def candidates(x):
    """Return per-center factors; verify all eligible scores and all winners."""
    frozen = localize(x)
    check_baseline(x, frozen)
    trace, decisions = compare(x, frozen["early"])
    if trace is None:
        return {}, decisions
    f = frames(x)
    energy = (f**2).mean(axis=1)
    expected = scores(energy, trace)
    grid = {}
    for j, i in enumerate(np.flatnonzero(trace.eligible)):
        c = int(trace.centers[i])
        e = energy[i:i+5]
        p = trace.frame_periodicity[i]
        factors = {}
        for name, weights in (("B", e), ("B2", e**.25),
                              ("B3", np.log1p(e/(.01*energy.max())))):
            level = float(weights.mean())
            periodic = float((weights*p).sum()/weights.sum())
            priority = float(trace.priority[i])
            score = float(expected[name][j])
            if not isclose(level*periodic*priority, score, rel_tol=1e-12):
                raise ValueError("Decomposition does not reproduce frozen score")
            factors[name] = (level, periodic, priority, score)
        grid[c] = dict(factors=factors, p=float(p.mean()),
                       change=float(spectral_change(f[i:i+5]).mean()))
    for m in ("B", "B2", "B3"):
        winner = max(grid, key=lambda c: grid[c]["factors"][m][-1], default=None)
        if winner != (decisions[m].center if decisions[m] else None):
            raise ValueError("Reconstructed winner differs from frozen result")
    return grid, decisions


def margin(grid, method, chosen, rival):
    """Signed log ratios: positive favors chosen, negative favors rival."""
    a = grid[chosen]["factors"][method]
    b = grid[rival]["factors"][method]
    terms = [10*log10(x/y) for x, y in zip(a, b, strict=True)]
    if not isclose(sum(terms[:3]), terms[3], abs_tol=1e-10):
        raise ValueError("Inconsistent score ratio")
    return dict(zip(("energy_db", "periodicity_db", "priority_db", "total_db"), terms))


def diagnose(grid, baseline, selected, method, bounds, readers):
    lo, hi = bounds
    b, c = baseline.center, selected.center
    old, new = lo <= b < hi, lo <= c < hi
    category = ("retained" if new else "lost") if old else ("gained" if new else "miss")
    inside = [t for t in grid if lo <= t < hi]
    row = dict(category=category, shift_ms=c-b, offset_start_ms=c-lo,
               pre_ms=max(0, min(c+35, lo)-(c-35)),
               overlap_ms=max(0, min(c+35, hi)-max(c-35, lo)),
               outside_both=all(not left <= c < right for left, right in readers),
               eligible_inside=len(inside), chosen_p=grid[c]["p"], base_p=grid[b]["p"],
               chosen_change=grid[c]["change"], base_change=grid[b]["change"])
    if category == "lost":
        # Hold the pair fixed across scoring rules, then check the best interior rival.
        rival = max(inside, key=lambda t: grid[t]["factors"][method][-1])
        for prefix, rule, other in (("before", "B", b), ("after", method, b),
                                    ("interior", method, rival)):
            for term, value in margin(grid, rule, c, other).items():
                row[f"{prefix}_{term}"] = value
        row["inside_is_b"] = rival == b
        row["priority_tips_pair"] = row["after_energy_db"] + row["after_periodicity_db"] < 0
        row["priority_tips_interior"] = row["interior_energy_db"] + row["interior_periodicity_db"] < 0
        # Keep the original energy term in this pair, not in the actual search.
        row["energy_tips_pair"] = row["before_energy_db"] + row["after_periodicity_db"] + row["after_priority_db"] < 0
    return row
