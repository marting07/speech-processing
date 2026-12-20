"""4.9.3: isolate the initial covariance and disjoint F3 observation regions."""
import numpy as np

from .f3_width import MODES, exchange, replay
from .smoothing_context import variance

PARTS = ("initial", "past", "current", "future")
TRIALS = (*PARTS, *MODES)


def regions(start, lo, i, hi, stop):
    """Absolute, half-open coordinates. Only the receiver's first frame sets P0."""
    if not 0 <= start <= lo <= i < hi <= stop:
        raise ValueError("Invalid common interval")
    return {
        "initial": slice(lo, lo + int(lo == start)),
        "past": slice(max(lo, start+1), i),
        "current": slice(i, i + int(i != start)),
        "future": slice(i+1, hi),
    }


def isolate(trace, receiver, donor, i):
    """Keep all decisions fixed and return both isolated and joint replays."""
    controls = {r["mode"]: r for r in exchange(trace, receiver, donor, i)}
    ref = controls["shared"]
    start, stop = ref["start"], ref["stop"]
    lo, hi = ref["shared_start"], ref["shared_stop"]
    hz = trace.measured[start:stop]
    bw = receiver.bw[start:stop]
    center = i-start
    own = replay(hz, bw, center)
    pieces = {}
    for mode, span in regions(start, lo, i, hi, stop).items():
        altered = bw.copy()
        altered[span.start-start:span.stop-start, 2] = donor.bw[span, 2]
        changes = variance(altered[:, 2]) != variance(bw[:, 2])
        trial = replay(hz, altered, center) if changes.any() else own
        if not np.array_equal(trial.raw[:2], own.raw[:2]):
            raise ArithmeticError("F1/F2 changed before guard")
        if not changes[:center+1].any() and trial.filtered != own.filtered:
            raise ArithmeticError("Noncausal filter")
        pieces[mode] = dict(changed_r=int(changes.sum()), trial_forward=trial.filtered,
                            trial_backward=float(trial.raw[2]), trial_final=float(trial.final[2]),
                            trial_guard=int(trial.fallback))
    if sum(r["changed_r"] for r in pieces.values()) != ref["changed_r"]:
        raise ArithmeticError("Incomplete R partition")
    central = pieces["initial" if center == 0 else "current"]
    if any(controls["center"][k] != v for k, v in central.items()):
        raise ArithmeticError("Central width not reproduced")
    return pieces, controls
