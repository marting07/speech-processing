"""4.9.1: trace F3 decisions without changing the candidate banks or tracker."""
from dataclasses import dataclass

import numpy as np

from .formant_cuts import admissible, recombine, reset_masks
from .formant_history import forward, intervals
from .formant_tracking import _smooth_run
from .smoothing_context import DT, boundary, check, widths

STAGES = ("available", "local", "dp", "final")
FILTER = ("dp", "forward", "backward", "final")


@dataclass(frozen=True)
class History:
    bw: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    filtered: np.ndarray
    raw: np.ndarray
    fallback: np.ndarray


def reconstruct(trace, pools):
    """Use full frozen DP runs, never truncate to the evaluation windows."""
    hz = trace.measured
    bw = widths(trace, pools)
    valid = admissible(hz) & np.isfinite(bw).all(axis=1) & (bw > 0).all(axis=1)
    resets = reset_masks(hz, valid)["shared"]
    start = np.full(len(hz), -1)
    stop = start.copy()
    filtered = np.full(len(hz), np.nan)
    raw = np.full_like(hz, np.nan)
    for a, b in intervals(valid, resets[:, 2]):
        start[a:b], stop[a:b] = a, b
        filtered[a:b] = forward(hz[a:b, 2], bw[a:b, 2])[:, 4]
        raw[a:b] = _smooth_run(hz[a:b], bw[a:b], DT)
        check(filtered[b-1], raw[b-1, 2])
    result = recombine(hz, valid, raw, resets)
    if not np.array_equal(result.final, trace.final, equal_nan=True):
        raise ArithmeticError("Frozen F3 smoother mismatch")
    return History(bw, start, stop, filtered, raw, result.fallback)


def describe(trace, pools, history, i, target):
    """References enter only here, after reconstruction."""
    if not np.isfinite(target):
        raise ValueError("Invalid F3 reference")
    frame = pools[i]
    values = dict.fromkeys(("local", *FILTER), "")
    info = dict(eligible=0, correct=0, nearest_error="", dp_bw="", past="", future="",
                left="", right="", fallback=0)
    if frame is not None:
        indices = np.unique(frame.triples[:, 2])
        errors = abs(frame.hz[indices]-target)
        a, b = int(history.start[i]), int(history.stop[i])
        if not 0 <= a <= i < b <= len(pools):
            raise ArithmeticError("Missing Kalman context")
        info.update(eligible=len(indices), correct=int((errors <= 100).sum()),
                    nearest_error=float(errors.min()), dp_bw=float(history.bw[i, 2]),
                    past=i-a, future=b-i-1, left=boundary(trace.measured, a),
                    right=boundary(trace.measured, b), fallback=int(history.fallback[i]))
        values.update(local=frame.hz[trace.local[i, 2]], dp=trace.measured[i, 2],
                      forward=history.filtered[i], backward=history.raw[i, 2],
                      final=trace.final[i, 2])
        if not np.isfinite(list(values.values())).all():
            raise ArithmeticError("Non-finite decision on a detected frame")
    hits = {k: int(v != "" and abs(v-target) <= 100) for k, v in values.items()}
    return dict(detected=int(frame is not None), available=int(info["correct"] > 0),
                **hits, **info, **{k+"_hz": v for k, v in values.items()})


def sequence(row, stages):
    return "".join(str(row[k]) for k in stages)


def compare(base, variant):
    """The four signed increments telescope separately on every observation."""
    for r in (base, variant):
        if not (max(r["local"], r["dp"]) <= r["available"] <= r["detected"]
                and max(r[k] for k in FILTER) <= r["detected"]):
            raise ArithmeticError("Impossible hit or supply")
    delta = {k: variant[k]-base[k] for k in (*STAGES, "forward", "backward")}
    parts = dict(supply=delta["available"], selection=delta["local"]-delta["available"],
                 path=delta["dp"]-delta["local"], smoothing=delta["final"]-delta["dp"])
    if sum(parts.values()) != delta["final"]:
        raise ArithmeticError("Unbalanced stage decomposition")
    event = {1: "gain", -1: "loss", 0: "hit" if base["final"] else "miss"}[delta["final"]]
    result = dict(group=f'{base["available"]}{variant["available"]}', event=event,
                  dp_pair=f'{base["dp"]}{variant["dp"]}', **parts)
    for prefix, row in (("base", base), ("new", variant)):
        result[prefix+"_sequence"] = sequence(row, STAGES)
        result[prefix+"_filter"] = sequence(row, FILTER)
        result.update({prefix+"_"+k: v for k, v in row.items()})
    return result
