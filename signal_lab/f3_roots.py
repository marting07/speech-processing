"""4.9.6: matched clean/noisy LPC geometry, with no change to tracking."""
from math import isfinite

from .formant_motion import BARRIERS, anchor, barrier, nearest
from .pole_models import ORDERS

STATES = ("accepted", *BARRIERS)
EVENTS = ("no_anchor", "source_tie", "gate", "unresolved", "empty", "ambiguous",
          "shift", "wide", "rejected", "retained")


def status(poles, target, active):
    if not isfinite(target) or (not active and poles is not None):
        raise ValueError("Invalid reference or periodicity")
    if anchor(poles, target) is not None:
        return "accepted"
    return barrier(poles, target, active)


def union(groups, target, active):
    """A positive detection is conclusive; a missing order prevents ruling it out."""
    if set(groups) != set(ORDERS):
        raise ValueError("Incomplete order set")
    available = tuple(z for group in groups.values() for z in group or ())
    if not active:
        if any(g is not None for g in groups.values()):
            raise ValueError("Nonperiodic frame with estimated roots")
        return "gate"
    if any(g is None for g in groups.values()) and anchor(available, target) is None:
        return "unresolved"
    return status(available, target, True)


def compare(clean, noisy, target, clean_active, noisy_active):
    """Use the target for scoring and choosing the clean anchor, not for its match."""
    before = status(clean, target, clean_active)
    after = status(noisy, target, noisy_active)
    row = dict(clean=before, noisy=after, event="no_anchor", replacement=None,
               src_hz=None, src_bw=None, src_radius=None, dst_hz=None, dst_bw=None,
               dst_radius=None, delta_hz=None, delta_bw=None, delta_radius=None)
    source = anchor(clean, target)
    if source is None:
        return row
    if sum(z.admitted and abs(z.hz-target) == abs(source.hz-target) for z in clean) != 1:
        row["event"] = "source_tie"
        return row
    row.update(src_hz=source.hz, src_bw=source.bw, src_radius=source.radius)
    if noisy is None:
        row["event"] = after
        return row
    if not noisy:
        row["event"] = "empty"
        return row
    dest = nearest(noisy, source)
    if dest is None or nearest(clean, dest) is not source:
        row["event"] = "ambiguous"
        return row
    if abs(dest.hz-target) > 100:
        event = "shift"
    elif dest.bw > 600:
        event = "wide"
    else:
        event = "retained" if dest.admitted else "rejected"
    row.update(event=event, replacement=int(event != "retained" and after == "accepted"),
               dst_hz=dest.hz, dst_bw=dest.bw, dst_radius=dest.radius,
               delta_hz=dest.hz-source.hz, delta_bw=dest.bw-source.bw,
               delta_radius=dest.radius-source.radius)
    return row
