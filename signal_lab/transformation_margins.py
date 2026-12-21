"""7.1.2: diagnostic F3 constraints, separate from reference-free inference."""
from dataclasses import replace

import numpy as np

from .consensus_variants import trajectory
from .formant_assignment import EPS, explain, replay
from .formant_costs import TERMS, check, term_bank
from .multiorder import choose


def local_margin(frame, terms, allowed):
    """Compare two local optima, not the DP choices."""
    roles = np.arange(3)
    free = choose(frame, "Consensus")
    options = frame.triples[allowed]
    costs = frame.consensus[options, roles].sum(axis=1)
    near = options[costs.argmin()]
    delta = terms[near, roles]-terms[free, roles]
    by_role = frame.consensus[near, roles]-frame.consensus[free, roles]
    check(delta.sum(axis=1), by_role)
    gap = costs.min()-frame.consensus[free, roles].sum()
    check(by_role.sum(), gap)
    if gap < -EPS:
        raise ArithmeticError("Negative local gap")
    return dict(local_gap=gap, local_f1=by_role[0], local_f2=by_role[1], local_f3=by_role[2],
                **dict(zip(TERMS, delta[2], strict=True)))


def audit(audio, baseline, target):
    """Reconstruct 4.5, then impose individual and simultaneous diagnostic limits."""
    if not np.isfinite(target):
        raise ValueError("Missing F3 target")
    fit, pools, path = replay(audio)
    if not np.array_equal(fit.smoothed, baseline, equal_nan=True):
        raise ArithmeticError("4.5 replay mismatch")
    terms = term_bank(audio, fit, pools) if any(p is not None for p in pools) else {}
    forced = list(pools)
    viable = 0
    events = []
    for i, frame in enumerate(pools):
        if frame is None:
            continue
        near = abs(frame.hz-target) <= 100
        allowed = near[frame.triples[:, 2]]
        if not allowed.any():
            continue
        viable += 1
        forced[i] = replace(frame, triples=frame.triples[allowed])
        if near[path[i][2]]:
            continue
        row = local_margin(frame, terms[i], allowed)
        cost = explain(pools, path, i, allowed)
        row.update(point=cost["point"], exterior=cost["local"]-cost["point"],
                   edge_f1=cost["edge_f1"], edge_f2=cost["edge_f2"], edge_f3=cost["edge_f3"],
                   path_gap=cost["gap"])
        check(sum(row[k] for k in ("point", "exterior", "edge_f1", "edge_f2", "edge_f3")),
              row["path_gap"])
        events.append(row)
    measured, smoothed = trajectory(forced)
    dp_hits = int((abs(fit.measured[:, 2]-target) <= 100).sum())
    if (dp_hits+len(events) != viable or (abs(measured[:, 2]-target) <= 100).sum() != viable
            or not np.array_equal(np.isfinite(smoothed), np.isfinite(baseline))):
        raise ArithmeticError("Constrained coverage mismatch")
    return smoothed, viable, dp_hits, events
