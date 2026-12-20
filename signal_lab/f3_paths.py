"""4.9.5: post-inference audit of coherent but incorrect F3 trajectories."""
import numpy as np

from . import robust_lpc as lpc
from .formant_assignment import EPS, explain
from .multiorder import choose

CAUSES = ("absent", "unresolved", "filtered", "blocked", "local_miss", "dp_loss")
FILTERS = ("frequency", "bandwidth", "spectrum")
COSTS = ("local_gap", "point", "exterior", "edge_f1", "edge_f2", "edge_f3", "gap")


def reconstruct_bank(panel, coeff, result):
    """Recover raw roots and D's modified costs discarded by track_bank."""
    active = np.flatnonzero(panel.periodic)
    scores = lpc.information_scores(panel.frames[active], coeff)["MDL"]
    roots = {p: lpc.durand_kerner(coeff[p]) for p in lpc.ORDERS}
    raw, changed = {}, list(result.pools)
    for j, i in enumerate(active):
        frame = result.pools[i]
        if frame is None:
            continue
        mag = panel.magnitude[i]
        raw[i] = {p: z[j] for p, z in roots.items()}
        poles = sorted((f, b, p) for p, z in raw[i].items() for f, b in lpc.candidates(z, mag))
        if not np.array_equal(np.array(poles), np.column_stack((frame.hz, frame.bw, frame.order))):
            raise ArithmeticError("Candidate reconstruction mismatch")
        terms = lpc.components(frame, mag, scores[j])
        changed[i] = lpc.alternatives(frame, terms, mag)["D"]
    paths = {"4.5": result.pools, "D": changed}
    for selector, pools in paths.items():
        trace = result.paths[selector]
        for i, pick in enumerate(lpc.best_path(pools)):
            if pick is not None and (not np.array_equal(trace.path[i], pick)
                                     or not np.array_equal(trace.local[i], choose(pools[i], "Consensus"))):
                raise ArithmeticError("Frozen selection mismatch")
    return raw, paths


def supply(roots, frame, target):
    """Count distinct orders at successive gates, not repeated poles."""
    if set(roots) != set(lpc.ORDERS) or not np.isfinite(target):
        raise ValueError("Incomplete LPC bank or reference")
    stable = in_band = width = missing = 0
    widths = []
    for z in roots.values():
        if not np.isfinite(z).all():
            missing += 1
            continue
        poles = z[(z.imag > 1e-7) & (abs(z) < 1)]
        hz = lpc.FS*np.angle(poles)/(2*np.pi)
        bw = -lpc.FS*np.log(abs(poles))/np.pi
        near = abs(hz-target) <= 100
        valid = near & (hz >= 100) & (hz <= 3750)
        widths.extend(bw[valid].tolist())
        stable += int(near.any())
        in_band += int(valid.any())
        width += int((valid & (bw >= 10) & (bw <= 600)).any())
    near = abs(frame.hz-target) <= 100
    third = frame.triples[:, 2]
    allowed = near[third]
    accepted = len(np.unique(frame.order[near]))
    eligible = len(np.unique(frame.order[third[allowed]]))
    if not eligible <= accepted <= width <= in_band <= stable <= len(roots)-missing:
        raise ArithmeticError("Inconsistent pole counts")
    gate = None
    if stable and not accepted:
        gate = "frequency" if not in_band else "bandwidth" if not width else "spectrum"
    return dict(stable=stable, in_band=in_band, width=width, accepted=accepted,
                eligible=eligible, unresolved_orders=missing, gate=gate,
                min_bw=min(widths, default=None), max_bw=max(widths, default=None)), allowed


def alternative(pools, trace, i, allowed):
    """Correct F3 only at i; all other choices are free, including F1 and F2."""
    frame = pools[i]
    cost = frame.consensus[frame.triples, np.arange(3)].sum(axis=1)
    local_gap = float(cost[allowed].min()-cost.min())
    result = explain(pools, trace.path, i, allowed)
    exterior = result["local"]-result["point"]
    terms = dict(local_gap=local_gap, point=result["point"], exterior=exterior,
                 edge_f1=result["edge_f1"], edge_f2=result["edge_f2"],
                 edge_f3=result["edge_f3"], gap=result["gap"])
    if not np.isfinite(list(terms.values())).all() or terms["gap"] < -EPS:
        raise ArithmeticError("Invalid constrained path")
    return terms


def diagnose(pools, roots, trace, i, target):
    frame = pools[i]
    counts, allowed = supply(roots, frame, target)
    local = float(frame.hz[trace.local[i, 2]])
    dp = float(trace.measured[i, 2])
    offset = dp-target
    terms = dict.fromkeys(COSTS)
    if abs(offset) <= 100:
        cause = "hit"
    elif not counts["stable"]:
        cause = "unresolved" if counts["unresolved_orders"] else "absent"
    elif not counts["accepted"]:
        cause = "filtered"
    elif not allowed.any():
        cause = "blocked"
    else:
        cause = "local_miss" if abs(local-target) > 100 else "dp_loss"
        terms = alternative(pools, trace, i, allowed)
    return dict(cause=cause, offset=offset, local=local, **counts, **terms)


def coherent(r):
    return r["neighbors"] == 2 and r["discrepancy"] <= 100


def episodes(rows):
    """One ordered transition per call. Stop at gaps, cuts, hits or sign changes."""
    runs = []
    last = -1
    for r in rows:
        i = r["frame"]
        if i <= last:
            raise ValueError("Expected unique chronological frames")
        last = i
        if not r["error"]:
            continue
        sign = "high" if r["offset"] > 0 else "low"
        if not runs or runs[-1]["stop"] != i or runs[-1]["sign"] != sign or r["start"] == i:
            runs.append(dict(start=i, stop=i, sign=sign, centers=0, large=0, available=0))
        run = runs[-1]
        run["stop"] = i+1
        run["centers"] += int(coherent(r))
        run["large"] += int(coherent(r) and abs(r["offset"]) > 350)
        run["available"] += int(r["eligible"] > 0)
        r["run_start"] = run["start"]
    return [dict(**run, length=run["stop"]-run["start"]) for run in runs if run["centers"]]
