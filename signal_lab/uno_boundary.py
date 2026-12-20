"""4.4.5: label frozen steps by their centers, not by the overlapping audio."""
from statistics import fmean

from .vowel_slopes import TERMS


def position(end, bounds):
    """The interval is half-open. A step ending exactly at the exit crosses it."""
    if bounds is None:
        return None
    lo, hi = bounds
    if not lo <= end-10 < hi:
        return "other"
    return "inside" if end < hi else "cross"


def classify(ends, bounds, readers=None):
    """For consensus require two identical labels as well as a valid interval."""
    groups = dict(inside=[], cross=[], discordant=[], contained=[])
    if bounds is None:
        return groups
    lo, hi = bounds
    for end in sorted(ends):
        if readers is None:
            kind = position(end, bounds)
        else:
            a, b = readers
            left, right = position(end, a), position(end, b)
            kind = left if left == right else "discordant"
        if kind in ("inside", "cross", "discordant"):
            groups[kind].append(end)
        if kind == "inside" and lo <= end-45 and end+35 <= hi:
            groups["contained"].append(end)
    if len(groups["cross"]) > 1:
        raise ValueError("Multiple exit steps on a single grid")
    return groups


def contrasts(groups, steps):
    """Each clip contributes at most one difference per comparison and term."""
    inside = groups["inside"]
    if not inside or not groups["cross"]:
        return
    end, = groups["cross"]
    for mode, controls in (("adjacent", [end-10] if end-10 in inside else []),
                           ("all_inside", inside)):
        if not controls:
            continue
        for term in TERMS:
            baseline = fmean(float(steps[t][term]) for t in controls)
            crossing = float(steps[end][term])
            delta = crossing-baseline
            yield dict(mode=mode, term=term, interior=baseline, crossing=crossing,
                       delta=0. if abs(delta) < 1e-12 else delta)


def interior_control(groups, steps):
    """Post hoc: compare two successive changes of slope on the same clip."""
    if not groups["cross"]:
        return
    end, = groups["cross"]
    if not {end-20, end-10}.issubset(groups["inside"]):
        return
    for term in TERMS:
        first, last, crossing = (float(steps[t][term]) for t in (end-20, end-10, end))
        before, at_exit = last-first, crossing-last
        yield dict(mode="interior_control", term=term, interior=before, crossing=at_exit,
                   delta=0. if abs(at_exit-before) < 1e-12 else at_exit-before)
