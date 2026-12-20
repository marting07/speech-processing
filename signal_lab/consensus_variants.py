"""Stage 4.8: alternative local costs, frozen pole sets, DP and smoother."""
from dataclasses import replace

import numpy as np

from .formant_assignment import replay
from .formant_costs import TERMS, term_bank
from .formant_tracking import best_path, smooth
from .multiorder import choose
from .pole_models import ORDERS
from .vowel_space import FS, HOP

VARIANTS = ("A", "B", "C", "D")


def flatness(power):
    """Scale-invariant geometric/arithmetic mean ratio; zero for silence."""
    p = np.asarray(power, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Expected a nonempty vector of finite powers")
    peak = p.max()
    if peak == 0:
        return 0.
    normalized = np.maximum(p/peak, 1e-12)
    return float(np.clip(np.exp(np.log(normalized).mean())/normalized.mean(), 0., 1.))


def role_support(frame):
    """One vote per other order eligible in this slot, including zero votes."""
    closeness = np.maximum(0., 1.-abs(frame.hz[:, None]-frame.hz[None, :])/150.)
    votes = np.zeros_like(frame.consensus)
    counts = np.zeros_like(votes)
    for k in range(3):
        eligible = np.unique(frame.triples[:, k])
        for order in ORDERS:
            voters = eligible[frame.order[eligible] == order]
            if len(voters):
                other = frame.order != order
                votes[other, k] += closeness[:, voters].max(axis=1)[other]
                counts[other, k] += 1
    return votes/np.maximum(counts, 1.)


def alternatives(frame, terms, spectrum):
    """Replace only registered terms; never write through shared pool arrays."""
    power = spectrum**2
    grid = np.arange(len(power))*FS/(2*(len(power)-1))
    global_q = flatness(power[1:-1])
    local_q = np.array([flatness(power[abs(grid-f) <= 500]) for f in frame.hz])
    width_delta = -.5*global_q*terms[:, :, TERMS.index("width")]
    support_delta = -.6*role_support(frame)-terms[:, :, TERMS.index("support")]
    contrast_delta = -.5*local_q[:, None]*terms[:, :, TERMS.index("contrast")]
    deltas = (width_delta, support_delta, contrast_delta,
              width_delta+support_delta+contrast_delta)
    return {name: replace(frame, consensus=frame.consensus+delta)
            for name, delta in zip(VARIANTS, deltas, strict=True)}


def trajectory(pools):
    path = best_path(pools)
    hz = np.full((len(pools), 3), np.nan)
    bw = np.full_like(hz, np.nan)
    for i, pick in enumerate(path):
        if pick is not None:
            hz[i] = pools[i].hz[pick]
            bw[i] = pools[i].bw[pick]
    return hz, smooth(hz, bw, HOP/FS)


def infer(audio):
    """Run the five paths on exactly the same full signal, without references."""
    baseline, pools, _ = replay(audio)
    measured, smoothed = trajectory(pools)
    if not (np.array_equal(measured, baseline.measured, equal_nan=True)
            and np.array_equal(smoothed, baseline.smoothed, equal_nan=True)):
        raise ArithmeticError("Frozen trajectory mismatch")
    variants = {name: [None]*len(pools) for name in VARIANTS}
    if any(frame is not None for frame in pools):
        bank = term_bank(audio, baseline, pools)
        for i, terms in bank.items():
            frame = pools[i]
            if not np.array_equal(frame.hz[choose(frame, "Consensus")], baseline.local[i]):
                raise ArithmeticError("Frozen local mismatch")
            for name, changed in alternatives(frame, terms, baseline.magnitude[i]).items():
                variants[name][i] = changed
    series = {"4.5": baseline.smoothed}
    for name, altered in variants.items():
        _, result = trajectory(altered)
        if not np.array_equal(np.isfinite(result), np.isfinite(baseline.smoothed)):
            raise ArithmeticError("Changed detection mask")
        series[name] = result
    return baseline.times, series
