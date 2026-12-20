"""4.3.5 diagnostics: reconstruct frozen B first; inspect annotations afterwards."""
from dataclasses import dataclass
from math import isclose, log10

import numpy as np

from .pitch import _curves
from .vowel_space import FRAME, HOP


@dataclass(frozen=True)
class Trace:
    centers: np.ndarray
    first_half: np.ndarray
    active: np.ndarray
    periodic: np.ndarray
    energy: np.ndarray
    base: np.ndarray
    priority: np.ndarray
    frame_periodicity: np.ndarray

    @property
    def eligible(self):
        return self.first_half & self.active & self.periodic

    @property
    def scores(self):
        return self.base * self.priority

    def best(self, mask):
        ids = np.flatnonzero(self.eligible & mask)
        return int(ids[self.scores[ids].argmax()]) if len(ids) else None


def reconstruct(x, decision):
    """Independently enumerate 70 ms windows on the original 8 kHz grid."""
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    frames = frames - frames.mean(axis=1, keepdims=True)
    e = (frames**2).mean(axis=1)
    p = _curves(frames, 100)[0][:, 16:].max(axis=1)
    active = (e >= .01*e.max()) & (e.max() >= 1e-8)
    idx = np.arange(len(e)-4)[:, None] + np.arange(5)
    centers = 15 + 10*idx[:, 2]
    midpoint = -1
    if active.any():
        first, last = np.flatnonzero(active)[[0, -1]]
        midpoint = 15 + 5*(first+last)
    half = centers <= midpoint
    energy_ok = active[idx].all(axis=1)
    periodic = (p[idx] >= .5).all(axis=1)
    valid = centers[half & energy_ok & periodic]
    priority = np.ones(len(centers))
    if len(valid):
        priority = np.exp2((valid[0]-centers)/100.)
    trace = Trace(centers, half, energy_ok, periodic, e[idx].mean(1),
                  (e*p)[idx].mean(1), priority, p[idx])
    best = trace.best(True)
    if (best is None) != (decision is None) or (best is not None and (
            decision.center != centers[best] or decision.end-decision.start != 70
            or not isclose(trace.scores[best], decision.score, rel_tol=1e-12))):
        raise ValueError("Trace disagrees with frozen B")
    return trace


def gate(trace, inside):
    """Separate blocking constraints without imposing an order on the two frame tests."""
    if not inside.any():
        return "grid"
    allowed = inside & trace.first_half
    if not allowed.any():
        return "midpoint"
    if (allowed & trace.eligible).any():
        return "eligible"
    energy = (allowed & trace.active).any()
    periodic = (allowed & trace.periodic).any()
    if energy and periodic:
        return "disjoint"
    if energy:
        return "periodicity"
    if periodic:
        return "energy"
    return "both"


def margin(trace, winner, rival):
    """Log ratios for the winning and best in-reference candidates, never a refit."""
    def db(values):
        return 10*log10(values[winner]/values[rival])

    energy = db(trace.energy)
    periodic = db(trace.base) - energy
    time = db(trace.priority)
    total = db(trace.scores)
    if not isclose(energy+periodic+time, total, abs_tol=1e-10):
        raise ValueError("Inconsistent factor decomposition")
    return dict(energy_db=energy, periodicity_db=periodic, priority_db=time,
                total_db=total, rival_ratio=float(trace.scores[rival]/trace.scores[winner]))


def inspect(trace, refs, readers):
    """Diagnose one clip. Unknown regions are not negatives."""
    start, end = refs["u"]
    inside = (trace.centers >= start) & (trace.centers < end)
    winner, rival = trace.best(True), trace.best(inside)
    if winner is None:
        raise ValueError("Unexpected missing decision on a 4.3.4 consensus clip")
    c = int(trace.centers[winner])
    direction = "early" if c < start else "late" if c >= end else "hit"
    reason = gate(trace, inside)
    if reason == "eligible":
        reason = "hit" if inside[winner] else "ranking"
    row = dict(direction=direction, reason=reason, duration_ms=end-start,
               grid=int(inside.sum()), admissible=int((inside & trace.eligible).sum()),
               offset_ms=c-(start+end)/2, boundary_ms=max(start-c, c-end, 0),
               outside_both=all(not lo <= c < hi for lo, hi in readers))
    for sound in "uno":
        if sound in refs:
            lo, hi = refs[sound]
            row[f"in_{sound}"] = lo <= c < hi
            row[f"overlap_{sound}_ms"] = max(0, min(c+35, hi)-max(c-35, lo))
    if "n" in refs:
        nasal, nasal_end = refs["n"]
        row["to_n_ms"] = nasal-c
        row["between_u_n"] = end <= c < nasal
        row["past_n"] = c >= nasal_end
    if reason == "periodicity":
        # Upper bound on the weakest frame among all otherwise valid windows.
        periods = trace.frame_periodicity[inside & trace.first_half & trace.active]
        row["best_min_periodicity"] = float(periods.min(axis=1).max())
        row["fewest_weak_frames"] = int((periods < .5).sum(axis=1).min())
        row["weak_first"] = bool(np.all(periods[:, 0] < .5))
        row["weak_last"] = bool(np.all(periods[:, -1] < .5))
    if reason == "ranking":
        row.update(margin(trace, winner, rival))
        row["rival_rank"] = 1 + int(np.count_nonzero(trace.eligible & (
            (trace.scores > trace.scores[rival]) |
            ((trace.scores == trace.scores[rival]) & (trace.centers < trace.centers[rival])))))
    return row
