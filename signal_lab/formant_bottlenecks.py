"""4.8.6: evidence and paired decisions along frozen formant trajectories."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .formant_origins import Evidence, evidence
from .formant_tradeoffs import pattern
from .pole_models import FS, ORDERS, fit_bank, prepare

SCOPES = {"F1": (0,), "F2": (1,), "F3": (2,), "F23": (1, 2), "joint": (0, 1, 2)}
FAILURES = ("nonperiodic", "no_pole", "range_bw", "support", "no_triple",
            "blocked", "local_and_dp", "dp_loss", "smooth_loss")


def bank_evidence(audio, times, pools):
    """Recover partial sets even when no triple survived in the original pool."""
    panel = prepare(audio, FS)
    if not np.array_equal(times, panel.times):
        raise ArithmeticError("Different analysis grid")
    bank = fit_bank(panel, "Burg")
    frames = []
    for i, (periodic, pool) in enumerate(zip(panel.periodic, pools, strict=True)):
        if periodic:
            roots = [bank.roots[p][i] for p in ORDERS]
            frames.append(evidence(roots, panel.magnitude[i], pool))
        else:
            if pool is not None:
                raise ArithmeticError("Pool on a rejected frame")
            frames.append(Evidence(False, np.empty(0), np.empty(0), np.empty(0), np.empty((0, 3))))
    return frames


def available(values, ref):
    """Earliest matching frequency leaves maximal room for each later role."""
    hz = np.sort(values)
    near = abs(hz[:, None]-ref) <= 100.
    singles = near.any(axis=0)
    result = {}
    for name, roles in SCOPES.items():
        start = 0
        for k in roles:
            matches = np.flatnonzero(near[start:, k])
            if not len(matches):
                result[name] = False
                break
            found = start+matches[0]
            start = np.searchsorted(hz, hz[found], side="right")
        else:
            result[name] = True
    return result, pattern(~singles)


@dataclass(frozen=True)
class Supply:
    periodic: bool
    detected: bool
    stable: dict
    in_range: dict
    admitted: dict
    feasible: dict
    missing_stable: str
    missing_admitted: str
    n_joint: int


def supply(frame, ref):
    if ref.shape != (3,) or not np.isfinite(ref).all() or not (np.diff(ref) > 0).all():
        raise ValueError("Expected three ordered reference frequencies")
    stable, missing_stable = available(frame.stable, ref)
    in_range, _ = available(frame.in_range, ref)
    admitted, missing_admitted = available(frame.admitted, ref)
    match = abs(frame.triples-ref) <= 100.
    feasible = {name: bool(match[:, roles].all(axis=1).any()) for name, roles in SCOPES.items()}
    for name in SCOPES:
        stages = (frame.periodic, stable[name], in_range[name], admitted[name], feasible[name])
        if any(b and not a for a, b in zip(stages, stages[1:])):
            raise ArithmeticError("Inconsistent candidate sets")
    return Supply(bool(frame.periodic), bool(len(frame.triples)), stable, in_range, admitted,
                  feasible, missing_stable, missing_admitted, int(match.all(axis=1).sum()))


def observations(pool, trace, i):
    if pool is None:
        if (not np.isnan(trace.final[i]).all() or not np.isnan(trace.measured[i]).all()
                or (trace.local[i] != -1).any() or (trace.path[i] != -1).any()):
            raise ArithmeticError("Unexpected selection on gap")
        return np.full((3, 3), np.nan)
    for pick in (trace.local[i], trace.path[i]):
        if not (pool.triples == pick).all(axis=1).any():
            raise ArithmeticError("Selected triple outside the original bank")
    if not np.array_equal(pool.hz[trace.path[i]], trace.measured[i]):
        raise ArithmeticError("DP pole mismatch")
    return np.stack((pool.hz[trace.local[i]], trace.measured[i], trace.final[i]))


def reason(bank, name, local, dp, final):
    if final:
        return "hit"
    if dp:
        return "smooth_loss"
    if bank.feasible[name]:
        return "dp_loss" if local else "local_and_dp"
    if not bank.periodic:
        return "nonperiodic"
    if not bank.stable[name]:
        return "no_pole"
    if not bank.in_range[name]:
        return "range_bw"
    if not bank.admitted[name]:
        return "support"
    return "blocked" if bank.detected else "no_triple"


def score(bank, values, ref):
    if not (np.isfinite(values).all() if bank.detected else np.isnan(values).all()):
        raise ValueError("Decision coverage mismatch")
    hits = abs(values-ref) <= 100.
    records = {}
    for name, roles in SCOPES.items():
        local, dp, final = map(bool, hits[:, roles].all(axis=1))
        possible = bank.feasible[name]
        if (local or dp) and not possible:
            raise ArithmeticError("Hit without admissible triple")
        why = reason(bank, name, local, dp, final)
        row = Counter(frames=1, periodic=int(bank.periodic), detected=int(bank.detected),
                      stable=int(bank.stable[name]), in_range=int(bank.in_range[name]),
                      admitted=int(bank.admitted[name]), feasible=int(possible),
                      local=int(local), dp=int(dp), final=int(final),
                      local_misses=int(possible and not local),
                      dp_gains=int(dp and not local), dp_losses=int(local and not dp),
                      smooth_gains=int(final and not dp), smooth_losses=int(dp and not final),
                      final_without_triple=int(final and not possible),
                      feasible_final_miss=int(possible and not final))
        if not final:
            row["fail_"+why] = 1
        records[name] = row
    return records
