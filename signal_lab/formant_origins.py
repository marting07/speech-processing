"""4.7.1: read-only reconstruction and per-frame audit of frozen 4.5."""
from dataclasses import dataclass

import numpy as np

from .formant_tracking import best_path, track
from .multiorder import _pools, choose
from .pole_models import ORDERS, fit_bank, prepare
from .robust_formants import candidates
from .vocal_tract import FS

FAILURES = ("nonperiodic", "no_pole", "range_bw", "support", "no_triple",
            "blocked", "local_and_dp", "dp_loss", "smooth_loss")


@dataclass(frozen=True)
class Evidence:
    periodic: bool
    stable: np.ndarray
    in_range: np.ndarray
    admitted: np.ndarray
    triples: np.ndarray


def evidence(roots, spectrum, pool):
    """Keep partial candidate sets even when 4.5 rejects the entire frame."""
    z = np.concatenate(roots)
    z = z[(z.imag > 1e-7) & (abs(z) < 1)]
    freq = FS*np.angle(z)/(2*np.pi)
    bw = -FS*np.log(abs(z))/np.pi
    ok = (freq >= 100) & (freq <= 3750) & (bw >= 10) & (bw <= 600)
    admitted = np.array(sorted(f for group in roots for f, _ in candidates(group, spectrum)))
    if pool is not None:
        if not np.array_equal(admitted, pool.hz):
            raise ValueError("Candidate replay mismatch")
        triples = pool.hz[pool.triples]
    else:
        triples = np.empty((0, 3))
    return Evidence(True, freq, freq[ok], admitted, triples)


def replay(samples):
    """No SNR, labels, boundaries or center frequencies enter this pass."""
    fit = track(samples)
    panel = prepare(samples, FS)
    bank = fit_bank(panel, "Burg")
    pools = _pools(panel, bank)
    frames = []
    for i, (pool, pick) in enumerate(zip(pools, best_path(pools), strict=True)):
        if pool is None:
            if pick is not None or any(not np.isnan(y[i]).all()
                                       for y in (fit.local, fit.measured, fit.smoothed)):
                raise ValueError("Gap mismatch")
        elif not (np.array_equal(pool.hz, fit.candidates[i])
                  and np.array_equal(pool.hz[choose(pool, "Consensus")], fit.local[i])
                  and np.array_equal(pool.hz[pick], fit.measured[i])
                  and np.array_equal(pool.bw[pick], fit.bandwidth[i])
                  and np.array_equal(pool.order[pick], fit.orders[i])
                  and np.isfinite(fit.smoothed[i]).all()):
            raise ValueError("Frozen path mismatch")
        if panel.periodic[i]:
            roots = [bank.roots[p][i] for p in ORDERS]
            frames.append(evidence(roots, panel.magnitude[i], pool))
        else:
            frames.append(Evidence(False, np.empty(0), np.empty(0), np.empty(0),
                                   np.empty((0, 3))))
    return fit, frames


@dataclass(frozen=True)
class Outcome:
    feasible: bool
    local: bool
    dp: bool
    final: bool
    error: float
    reason: str


def reason(frame, target, feasible, local, dp, final):
    if final:
        return "hit"
    if dp:
        return "smooth_loss"
    if feasible:
        return "dp_loss" if local else "local_and_dp"
    if not frame.periodic:
        return "nonperiodic"
    for values, failure in ((frame.stable, "no_pole"), (frame.in_range, "range_bw"),
                            (frame.admitted, "support")):
        if not (abs(values-target) <= 100).any():
            return failure
    return "blocked" if len(frame.triples) else "no_triple"


def diagnose(frame, target, local, measured, smoothed):
    """F2, F3 and their intersection, which must use one and the same triple."""
    if not np.isfinite(target).all():
        raise ValueError("Missing frame reference")
    viable = abs(frame.triples[:, 1:]-target[1:]) <= 100
    errors = abs(np.array([local, measured, smoothed])[:, 1:]-target[1:])
    hits = errors <= 100
    out = {}
    for j, name in enumerate(("F2", "F3")):
        feasible = bool(viable[:, j].any())
        a, b, c = map(bool, hits[:, j])
        if not feasible and (a or b):
            raise ValueError("Impossible assignment")
        out[name] = Outcome(feasible, a, b, c, float(errors[2, j]),
                            reason(frame, target[j+1], feasible, a, b, c))
    possible = bool(viable.all(axis=1).any())
    a, b, c = map(bool, hits.all(axis=1))
    if not possible and (a or b):
        raise ValueError("Impossible joint assignment")
    out["joint"] = Outcome(possible, a, b, c, float(errors[2].max()), "")
    return out
