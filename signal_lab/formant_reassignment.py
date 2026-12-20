"""4.7.5: read-only F2 failure analysis and constrained path costs."""
import numpy as np

from .formant_assignment import EPS, contrast, explain
from .formant_motion import anchor, barrier
from .formant_origins import diagnose


def event(before, after):
    if before:
        return "kept" if after else "loss"
    return "gain" if after else "miss"


def endpoint(fit, frame, bank, i, ref):
    out = diagnose(frame, ref, fit.local[i], fit.measured[i], fit.smoothed[i])
    f2, f3 = out["F2"], out["F3"]
    row = dict(lpc12=anchor(bank[12], ref[1]) is not None,
               admitted=anchor(bank["union"], ref[1]) is not None,
               feasible=f2.feasible, local=f2.local, dp=f2.dp, final=f2.final,
               f3_lpc12=anchor(bank[12], ref[2]) is not None,
               f3_admitted=anchor(bank["union"], ref[2]) is not None,
               f3_feasible=f3.feasible, joint=out["joint"].feasible,
               f3_dp=f3.dp, f3_final=f3.final)
    reason = f2.reason
    if not row["admitted"] and not f2.final:
        reason = barrier(bank["union"], ref[1], frame.periodic)
    if row["feasible"] and not row["admitted"]:
        raise ArithmeticError("Inconsistent F2 evidence")
    result = {k: int(v) for k, v in row.items()}
    result["reason"] = reason
    for k in (1, 2):
        result[f"order{k+1}"] = int(fit.orders[i, k])
        for stage in ("local", "measured", "smoothed"):
            hz = getattr(fit, stage)[i, k]
            result[f"{stage}{k+1}"] = round(float(hz), 6) if np.isfinite(hz) else ""
    result["f2_at_f3"] = int(abs(fit.measured[i, 1]-ref[2]) <= 100)
    result["f3_at_f2"] = int(abs(fit.measured[i, 2]-ref[1]) <= 100)
    return result


def _run(pools, i):
    start, stop = i, i+1
    while start and pools[start-1] is not None:
        start -= 1
    while stop < len(pools) and pools[stop] is not None:
        stop += 1
    return range(start, stop)


def constrained(pools, path, i, target):
    """Cost of a feasible F2 rescue, first free, then keeping every F3 pick."""
    frame = pools[i]
    near = abs(frame.hz-target) <= 100
    allowed = near[frame.triples[:, 1]]
    if near[path[i][1]] or not allowed.any():
        raise ValueError("Expected an omitted, feasible F2")
    costs = explain(pools, path, i, allowed)
    locked = {j: pools[j].triples[:, 2] == path[j][2] for j in _run(pools, i)}
    locked[i] &= allowed
    if not locked[i].any():
        return dict(**costs, lock="blocked", locked_gap="", extra="")
    _, local, edges = contrast(pools, path, locked)
    gap = float(local.sum()+edges.sum())
    extra = gap-costs["gap"]
    if extra < -EPS or np.any(abs(edges[:, 2]) > EPS):
        raise ArithmeticError("Invalid F3-constrained optimum")
    return dict(**costs, lock="extra" if extra > EPS else "equal",
                locked_gap=gap, extra=extra)


def compare(before, after, i, ref):
    """Both endpoints are already frozen; the reference is diagnostic only."""
    rows = []
    for fit, frames, bank, _, _ in (before, after):
        rows.append(endpoint(fit, frames[i], bank[i], i, ref))
    a, b = rows
    change = event(a["final"], b["final"])
    detected = a["order3"] != 0 and b["order3"] != 0
    jump = abs(after[0].measured[i, 2]-before[0].measured[i, 2])
    result = dict(event=change, f2_candidate=event(a["lpc12"], b["lpc12"]),
                  f3_candidate=event(a["f3_lpc12"], b["f3_lpc12"]),
                  f3_union=event(a["f3_admitted"], b["f3_admitted"]),
                  f3_result=event(a["f3_final"], b["f3_final"]),
                  both_detected=int(detected), f3_jump=int(detected and jump > 350),
                  f3_order_change=int(detected and a["order3"] != b["order3"]))
    for prefix, row in zip(("before", "after"), rows, strict=True):
        result.update({f"{prefix}_{name}": val for name, val in row.items()})
    margin = None
    if change in ("loss", "gain"):
        failure = before if change == "gain" else after
        failed = a if change == "gain" else b
        result["failure"] = failed["reason"]
        if failed["feasible"] and not failed["dp"]:
            margin = constrained(failure[3], failure[4], i, ref[1])
    else:
        result["failure"] = ""
    return result, margin
