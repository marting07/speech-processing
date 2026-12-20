"""4.4.4: decompose the frozen E trajectory without phonetic annotations."""
from math import isclose, log10
from statistics import fmean

from .vowel_geometry import geometry
from .vowel_regression import margin

TERMS = ("energy_db", "periodicity_db", "priority_db", "total_db")
PRIORITY_STEP = -10*log10(2)/10


def decompose(grid):
    """Verify each contiguous step, and summarize only uninterrupted rises."""
    stats, path = geometry({c: r["factors"]["E"][-1] for c, r in grid.items()})
    steps = {}
    for point in path:
        c = point["center_ms"]
        if point["slope_db"] is None:
            continue
        terms = margin(grid, "E", c, c-10)
        if (not isclose(terms["total_db"], point["slope_db"], abs_tol=1e-10)
                or not isclose(terms["priority_db"], PRIORITY_STEP, abs_tol=1e-10)):
            raise ValueError("Inconsistent E slope or priority")
        steps[c] = terms

    rise = None
    if stats.get("shape") == "rise":
        end = stats["winner_ms"]
        start = end-stats["history_ms"]
        ascent = [steps[t] for t in range(start+10, end+1, 10)]
        endpoint = margin(grid, "E", end, start)
        means = {k: fmean(step[k] for step in ascent) for k in TERMS}
        if any(not isclose(means[k], endpoint[k]/len(ascent), abs_tol=1e-10) for k in TERMS):
            raise ValueError("Slope means differ from endpoint ratios")
        rise = dict(length=len(ascent), exact=means, last=steps[end])
    return stats, path, steps, rise
