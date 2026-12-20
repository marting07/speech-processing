"""4.8.1: read-only traces for frozen 4.5 and Consensus D."""
from dataclasses import dataclass

import numpy as np

from .consensus_variants import alternatives
from .formant_assignment import EPS, replay
from .formant_costs import term_bank
from .formant_tracking import best_path, smooth
from .multiorder import choose
from .vowel_space import FS, HOP

ROLES = ("F1", "F2", "F3")


@dataclass(frozen=True)
class Trace:
    local: np.ndarray
    path: np.ndarray
    orders: np.ndarray
    measured: np.ndarray
    final: np.ndarray


def trace(pools, path):
    local = np.full((len(pools), 3), -1, dtype=int)
    picks = local.copy()
    orders = np.zeros_like(local)
    hz = np.full(local.shape, np.nan)
    widths = hz.copy()
    for i, (frame, pick) in enumerate(zip(pools, path, strict=True)):
        if frame is not None:
            local[i] = choose(frame, "Consensus")
            picks[i] = pick
            orders[i] = frame.order[pick]
            hz[i] = frame.hz[pick]
            widths[i] = frame.bw[pick]
    return Trace(local, picks, orders, hz, smooth(hz, widths, HOP/FS))


def reconstruct(audio, times, series):
    fit, pools, path = replay(audio)
    if not np.array_equal(times, fit.times):
        raise ValueError("Unexpected frame grid")
    changed = [None]*len(pools)
    if any(p is not None for p in pools):
        for i, terms in term_bank(audio, fit, pools).items():
            changed[i] = alternatives(pools[i], terms, fit.magnitude[i])["D"]
    base = trace(pools, path)
    variant = trace(changed, best_path(changed))
    for name, result in (("4.5", base), ("D", variant)):
        if not np.array_equal(result.final, series[name], equal_nan=True):
            raise ArithmeticError("Smoothed trajectory replay mismatch")
    return base, variant, pools


def state(a, b):
    return ("kept" if b else "loss") if a else ("gain" if b else "miss")


def pattern(mask):
    return "+".join(k for k, flag in zip(ROLES, mask, strict=True) if flag) or "none"


def diagnose(base, variant, frame, i, ref):
    """Classify one detected pair. Common omissions are handled separately."""
    obs = np.stack((base.measured[i], variant.measured[i]))
    final = np.stack((base.final[i], variant.final[i]))
    if not (np.isfinite(obs).all() and np.isfinite(final).all() and np.isfinite(ref).all()):
        raise ValueError("Missing observation or reference")
    errors = abs(final-ref)
    hits = errors <= 100
    dp_hits = abs(obs-ref) <= 100
    joint = state(*hits.all(axis=1))
    dp = state(*dp_hits.all(axis=1))
    local_changed = base.local[i] != variant.local[i]
    path_changed = base.path[i] != variant.path[i]
    roles = [state(a, b) for a, b in hits.T]
    conflict = roles[1:] in (["gain", "loss"], ["loss", "gain"])
    possible = False
    if conflict:
        near = abs(frame.hz[frame.triples[:, 1:]]-ref[1:]) <= 100
        possible = bool(near.all(axis=1).any())
    detail = dict(event=joint, dp_event=dp, base_failed=pattern(~hits[0]),
                  d_failed=pattern(~hits[1]), local_changed=pattern(local_changed),
                  dp_changed=pattern(path_changed), f23_conflict=int(conflict),
                  f23_feasible=int(possible) if conflict else "")
    for k, role in enumerate(ROLES):
        detail[role+"_state"] = roles[k]
        detail[role+"_ref"] = float(ref[k])
        for j, (name, result) in enumerate((("base", base), ("d", variant))):
            key = role+"_"+name+"_"
            detail[key+"local_index"] = int(result.local[i, k])
            detail[key+"dp_index"] = int(result.path[i, k])
            detail[key+"order"] = int(result.orders[i, k])
            detail[key+"dp_hz"] = float(obs[j, k])
            detail[key+"final_hz"] = float(final[j, k])
            detail[key+"error"] = float(errors[j, k])
    return detail


def error_counts(row, role):
    delta = row[role+"_d_error"]-row[role+"_base_error"]
    return dict(frames=1, improved=int(delta < -EPS), worse=int(delta > EPS),
                unchanged=int(abs(delta) <= EPS), error_delta=delta,
                reduced_hz=max(-delta, 0.), added_hz=max(delta, 0.),
                joint_changes=int(row["event"] in ("gain", "loss")))
