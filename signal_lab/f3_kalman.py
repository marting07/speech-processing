"""4.10.2: read-only diagnostics of the frozen Kalman path and common context."""
from dataclasses import dataclass

import numpy as np

from . import robust_lpc
from .f3_regressions import FILTER, describe, reconstruct
from .formant_cuts import admissible
from .formant_history import forward
from .formant_tracking import _smooth_run
from .lpc_estimators import adaptive_correlation
from .pole_models import FS, burg, prepare
from .smoothing_context import DT, check, variance

BANKS = ("Burg", "LPC-E")
CENTERS = range(8, 14)


def infer(wave):
    panel = prepare(wave, FS)
    active = panel.periodic
    if active.any():
        spectrum, floor = robust_lpc.noise_profile(panel.frames)
        models = (dict(burg(panel.frames[active])),
                  adaptive_correlation(abs(spectrum)**2, floor, active))
    else:
        models = ({}, {})
    return panel.times, {name: robust_lpc.track_bank(panel, model)
                         for name, model in zip(BANKS, models, strict=True)}


@dataclass(frozen=True)
class Audit:
    history: object
    log: np.ndarray
    common: np.ndarray
    swapped: np.ndarray
    extent: np.ndarray


def inspect(trace, pools):
    history = reconstruct(trace, pools)
    hz = trace.measured
    log = np.full((len(hz), 5), np.nan)
    for a in np.unique(history.start[history.start >= 0]):
        b = history.stop[a]
        log[a:b] = forward(hz[a:b, 2], history.bw[a:b, 2])
        for i in CENTERS:
            if a <= i < b:
                end = _smooth_run(hz[a:i+1], history.bw[a:i+1], DT)[-1, 2]
                check(log[i, 4], end)
    if not np.array_equal(log[:, 4], history.filtered, equal_nan=True):
        raise ArithmeticError("Inconsistent forward path")
    missing = np.full(len(hz), np.nan)
    return Audit(history, log, missing, missing.copy(), np.full((len(hz), 2), -1))


def common_replay(hz, bw, donor):
    """One shared interval only. Never splice through a gap or a shared reset."""
    if (not len(hz) or hz.shape != bw.shape or donor.shape != (len(hz),)
            or not admissible(hz).all() or (abs(np.diff(hz, axis=0)) > 350).any()
            or not (np.isfinite(bw) & (bw > 0)).all()
            or not (np.isfinite(donor) & (donor > 0)).all()):
        raise ValueError("Invalid common interval")
    altered = bw.copy()
    altered[:, 2] = donor
    results = []
    for widths in (bw, altered):
        raw = _smooth_run(hz, widths, DT)
        fallback = ~admissible(raw)
        raw[fallback] = hz[fallback]
        results.append(raw[:, 2])
    return results


def paired(models, selector):
    paths = [models[k].paths[selector] for k in BANKS]
    audits = [inspect(path, models[k].pools) for k, path in zip(BANKS, paths, strict=True)]
    for i in CENTERS:
        if any(x.history.start[i] < 0 for x in audits) or audits[0].extent[i, 0] >= 0:
            continue
        a = max(x.history.start[i] for x in audits)
        b = min(x.history.stop[i] for x in audits)
        for j, audit in enumerate(audits):
            own, other = audit.history, audits[1-j].history
            audit.extent[a:b] = a, b
            audit.common[a:b], audit.swapped[a:b] = common_replay(
                paths[j].measured[a:b], own.bw[a:b], other.bw[a:b, 2])
            if a == own.start[i] and b == own.stop[i]:
                if not np.array_equal(audit.common[a:b], paths[j].final[a:b, 2]):
                    raise ArithmeticError("Unchanged context differed")
    return dict(zip(BANKS, audits, strict=True))


def observation(model, selector, audit, i, target):
    path = model.paths[selector]
    r = describe(path, model.pools, audit.history, i, target)
    row = {k: r[k] for k in ("detected", "available", "local", *FILTER, "dp_bw",
                              "past", "future", "left", "right", "fallback")}
    row["target"] = target
    row.update(dict.fromkeys(("R", "prediction", "innovation", "S", "gain",
                              "shared_past", "shared_future", "common_error", "swapped_error"), ""))
    row.update({k+"_error": r[k+"_hz"]-target if r["detected"] else "" for k in FILTER})
    if not r["detected"]:
        return row
    row["R"] = variance(r["dp_bw"])
    if r["past"]:
        prior, innovation, s, gain, filtered = audit.log[i]
        check(filtered-r["dp_hz"], (gain-1.)*innovation)
        row.update(prediction=prior, innovation=innovation, S=s, gain=gain)
    a, b = audit.extent[i]
    if a >= 0:
        row.update(shared_past=i-a, shared_future=b-i-1,
                   common_error=audit.common[i]-target, swapped_error=audit.swapped[i]-target)
    return row


def partition(b, e):
    """Symmetric two-factor decomposition on binary hits, plus nonshared effects."""
    delta = e["final"]-b["final"]
    shared = b["detected"] and e["detected"]
    if any((r[k] != "") != bool(shared) for r in (b, e) for k in ("common_error", "swapped_error")):
        raise ValueError("Unpaired common interval")
    if not shared:
        return dict(shared=0, b_common=0, e_common=0, b_swap=0, e_swap=0,
                    unpaired=delta, context=0, widths=0., receiver=0.)
    bb, be, ee, eb = (int(abs(r[k]) <= 100.) for r in (b, e)
                      for k in ("common_error", "swapped_error"))
    return dict(shared=1, b_common=bb, e_common=ee, b_swap=be, e_swap=eb,
                unpaired=0, context=delta-(ee-bb), widths=((be-bb)+(ee-eb))/2,
                receiver=((eb-bb)+(ee-be))/2)
