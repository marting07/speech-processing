"""4.8.11: first barrier to placing a correct F3 in the frozen mixed-order pool."""
import numpy as np

from .formant_motion import BARRIERS, anchor, barrier, describe
from .multiorder import _pools
from .pole_models import FS, ORDERS, fit_bank, prepare

BANKS = (*ORDERS, "union")
OUTCOMES = (*BARRIERS, "no_triple", "blocked", "available")


def analyze(audio):
    """Rebuild the original bank without any reference or tracker decisions."""
    panel = prepare(audio, FS)
    bank = fit_bank(panel, "Burg")
    return panel, bank, _pools(panel, bank)


def eligibility(groups, pool, target):
    """Count orders of correct third poles, not orders of entire triples."""
    if pool is None:
        return set()
    admitted = sorted((z.hz, z.bw, p) for p in ORDERS for z in groups[p] or () if z.admitted)
    actual = list(zip(pool.hz, pool.bw, pool.order, strict=True))
    if admitted != actual:
        raise ArithmeticError("Different admitted poles or order provenance")
    indices = np.unique(pool.triples[:, 2])
    near = indices[abs(pool.hz[indices]-target) <= 100]
    return set(map(int, pool.order[near]))


def diagnose(groups, periodic, pool, target):
    if not np.isfinite(target):
        raise ValueError("Missing F3 reference")
    eligible = eligibility(groups, pool, target)
    union = tuple(z for p in ORDERS for z in groups[p] or ())
    if all(groups[p] is None for p in ORDERS):
        union = None
    row = dict(n_orders=len(eligible))
    for p in BANKS:
        poles = groups[p] if p != "union" else union
        if anchor(poles, target) is None:
            reason = barrier(poles, target, periodic)
        elif pool is None:
            reason = "no_triple"
        elif p in eligible or (p == "union" and eligible):
            reason = "available"
        else:
            reason = "blocked"
        row[f"stage_{p}"] = reason
        row[f"distance_{p}"] = (min(abs(z.hz-target) for z in poles)
                                if reason == "absent" and poles else "")
        row[f"width_{p}"] = (min(z.bw for z in poles if abs(z.hz-target) <= 100
                                 and 100 <= z.hz <= 3750) if reason == "wide" else "")
    if bool(eligible) != (row["stage_union"] == "available"):
        raise ArithmeticError("Inconsistent union")
    return row


def measure(data, i, ref, base, variant):
    panel, bank, pools = data
    pool = pools[i]
    periodic = bool(panel.periodic[i])
    groups = {p: describe(bank.roots[p][i], panel.magnitude[i]) if periodic else None
              for p in ORDERS}
    detail = diagnose(groups, periodic, pool, ref[2])
    detected = pool is not None
    available = detail["n_orders"] > 0
    viable = bool(detected and (abs(pool.hz[pool.triples]-ref) <= 100).all(axis=1).any())
    for obs in (base, variant):
        if (detected, available, viable) != (obs["detected"], obs["available"], obs["viable"]):
            raise ArithmeticError("4.8.10 availability mismatch")
    group = ("available" if available else "missing") if detected else "gap"
    gap = "" if detected else ("no_triple" if periodic else "gate")
    return dict(group=group, gap=gap, f3_ref=float(ref[2]), base_final=base["final_f3"],
                d_final=variant["final_f3"], **detail)
