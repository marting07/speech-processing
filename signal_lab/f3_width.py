"""4.9.2: counterfactual F3 measurement widths on fixed, aligned DP intervals."""
from dataclasses import dataclass

import numpy as np

from .formant_cuts import admissible
from .formant_history import forward
from .formant_tracking import _smooth_run
from .smoothing_context import DT, check, variance

MODES = ("shared", "center", "neighbors")
STAGES = ("forward", "backward", "final")


@dataclass(frozen=True)
class Replay:
    filtered: float
    raw: np.ndarray
    final: np.ndarray
    fallback: bool


def replay(hz, bw, center):
    """Keep the joint output guard; do not splice a donor frequency into the path."""
    if not 0 <= center < len(hz) or not np.isfinite(bw).all() or not (bw > 0).all():
        raise ValueError("Invalid interval or bandwidth")
    filtered = forward(hz[:, 2], bw[:, 2])[:, 4]
    smooth = _smooth_run(hz, bw, DT)
    check(filtered[-1], smooth[-1, 2])
    raw = smooth[center]
    fallback = not admissible(raw[None, :])[0]
    return Replay(float(filtered[center]), raw, hz[center] if fallback else raw, fallback)


def transplant(bw, other, left, center, right, mode):
    """Coordinates refer to the receiver; other contains just the shared F3 span."""
    if mode not in MODES or not 0 <= left <= center < right <= len(bw):
        raise ValueError("Expected a shared interval around the center")
    if other.shape != (right-left,) or not np.isfinite(other).all() or not (other > 0).all():
        raise ValueError("Invalid donor widths")
    changed = bw.copy()
    if mode == "center":
        changed[center, 2] = other[center-left]
    else:
        changed[left:right, 2] = other
        if mode == "neighbors":
            changed[center, 2] = bw[center, 2]
    return changed


def exchange(trace, receiver, donor, i):
    """Run all conditions before looking at the reference or the original outcome."""
    start, stop = int(receiver.start[i]), int(receiver.stop[i])
    lo, hi = max(start, int(donor.start[i])), min(stop, int(donor.stop[i]))
    if not 0 <= start <= lo <= i < hi <= stop <= len(trace.measured):
        raise ValueError("Missing shared center")
    hz, bw = trace.measured[start:stop], receiver.bw[start:stop]
    if not admissible(hz).all() or (abs(np.diff(hz, axis=0)) > 350.).any():
        raise ArithmeticError("Receiver crosses a frozen cut")
    center = i-start
    original = replay(hz, bw, center)
    check(original.filtered, receiver.filtered[i])
    if (not np.array_equal(original.raw, receiver.raw[i])
            or original.fallback != receiver.fallback[i]
            or not np.array_equal(original.final, trace.final[i])):
        raise ArithmeticError("Control differs from 4.9.1")
    observations = []
    for mode in MODES:
        altered = transplant(bw, donor.bw[lo:hi, 2], lo-start, center, hi-start, mode)
        trial = replay(hz, altered, center)
        if not np.array_equal(trial.raw[:2], original.raw[:2]):
            raise ArithmeticError("Changed another formant before the guard")
        old, new = variance(bw[:, 2]), variance(altered[:, 2])
        changed = new != old
        if not changed.any() and (trial.filtered != original.filtered
                                  or not np.array_equal(trial.raw, original.raw)):
            raise ArithmeticError("Identity intervention changed output")
        if not changed[:center+1].any() and trial.filtered != original.filtered:
            raise ArithmeticError("Future widths changed the forward filter")
        observations.append(dict(mode=mode, start=start, stop=stop, shared_start=lo,
                                 shared_stop=hi, changed_r=int(changed.sum()),
                                 changed_initial=int(changed[0]), own_bw=float(bw[center, 2]),
                                 trial_bw=float(altered[center, 2]), own_r=float(old[center]),
                                 trial_r=float(new[center]), dp=float(hz[center, 2]),
                                 own_forward=original.filtered, trial_forward=trial.filtered,
                                 own_backward=float(original.raw[2]), trial_backward=float(trial.raw[2]),
                                 own_final=float(original.final[2]), trial_final=float(trial.final[2]),
                                 own_guard=int(original.fallback), trial_guard=int(trial.fallback),
                                 lower_changed=int(not np.array_equal(original.final[:2], trial.final[:2]))))
    return observations


def score(row, target):
    if not np.isfinite(target) or abs(row["dp"]-target) <= 100:
        raise ValueError("Expected a DP miss in group 00")
    result = dict(row, target_hz=target)
    for stage in STAGES:
        for side in ("own", "trial"):
            key = side+"_"+stage
            error = abs(row[key]-target)
            if not np.isfinite(error):
                raise ArithmeticError("Invalid frequency")
            result[key+"_error"] = error
            result[key+"_hit"] = int(error <= 100)
    return result
