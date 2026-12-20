"""4.4.2: inspect the frozen search after selection, never rescore excluded windows."""
from math import log10

import numpy as np

from .uno_b_trace import gate
from .vowel_regression import margin


def overlap_ms(center, bounds):
    lo, hi = bounds
    return max(0, min(center+35, hi)-max(center-35, lo))


def score_path(grid, winner, bounds):
    """Eligible windows in time order, relative to the selected center and score."""
    for c in sorted(grid):
        yield dict(relative_ms=c-winner, inside=bounds[0] <= c < bounds[1],
                   overlap_ms=overlap_ms(c, bounds), **margin(grid, "E", c, winner))


def compare_support(search, grid, winner, bounds):
    """Separate center admissibility from positive window overlap and ranking."""
    lo, hi = bounds
    if lo >= hi or overlap_ms(winner, bounds):
        raise ValueError("Expected a valid disjoint reference")
    centers = search.centers
    if set(grid) != set(centers[search.eligible]):
        raise ValueError("E grid differs from the frozen gates")

    def score(c):
        return grid[c]["factors"]["E"][-1]

    order = sorted(grid, key=lambda c: (-score(c), c))
    if not order or order[0] != winner:
        raise ValueError("Unexpected E winner")
    regions = {"center": (lo <= centers) & (centers < hi),
               "overlap": (centers+35 > lo) & (centers-35 < hi)}
    for kind, mask in regions.items():
        allowed = mask & search.first_half
        valid = set(centers[mask & search.eligible])
        reason = gate(search, mask)
        if reason == "disjoint":
            reason = "separate_gate_passes"
        row = dict(region=kind, windows=int(mask.sum()), half=int(allowed.sum()),
                   energy_ok=int((allowed & search.active).sum()),
                   periodicity_ok=int((allowed & search.periodic).sum()),
                   eligible=len(valid), reason="ranking" if valid else reason)
        if valid:
            rival = next(c for c in order if c in valid)
            row.update(rank=order.index(rival)+1, shift_ms=winner-rival,
                       rival_overlap_ms=overlap_ms(rival, bounds),
                       **margin(grid, "E", winner, rival))
            # Follow the actual eligible path, not a line across missing centers.
            path = sorted((c for c in order if min(rival, winner) <= c <= max(rival, winner)),
                          reverse=rival > winner)
            contiguous = len(path)-1 == abs(winner-rival)//10
            row.update(contiguous=contiguous, decreases=None, dip_db=None)
            if contiguous:
                scores = np.array([score(c) for c in path])
                row.update(decreases=int(np.count_nonzero(np.diff(scores) < 0)),
                           dip_db=10*log10(score(rival)/scores.min()))
        yield row
