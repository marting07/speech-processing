"""7.1.1: synthetic-only fixed-plan controls and post-hoc F3 evidence."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import formant_energy as energy, formant_motion as motion, formant_origins as origins
from . import psola, voice_transform
from .controlled_speech import STEADY
from .formant_tracking import track
from .pole_models import ORDERS

SCALE = .9
REASONS = (*motion.BARRIERS, "no_triple", "blocked", "local_and_dp", "dp_loss", "smooth_loss")


@dataclass(frozen=True)
class Run:
    start: int
    stop: int
    marks: np.ndarray
    radii: np.ndarray
    span: int


def plan(x):
    runs = []
    for start, stop, periods in psola._runs(x):
        marks = psola._epochs(x[start:stop], periods)
        if len(marks) >= 2:
            runs.append(Run(start, stop, marks, np.rint(periods[marks]).astype(int),
                            int(np.ceil(round(max(periods))/SCALE))))
    return tuple(runs)


def render(x, runs):
    """Replay only pitch=duration=1 at 0.90. Never re-detect on a component."""
    y = psola._regular(x, len(x), 1.)
    for run in runs:
        part = slice(run.start, run.stop)
        n = run.stop-run.start
        sums, weights = np.zeros(n), np.zeros(n)
        offsets = np.arange(1-run.span, run.span)
        table = (offsets, *voice_transform._kernel(offsets, SCALE))
        for m, radius in zip(run.marks, run.radii, strict=True):
            voice_transform._scaled_grain(x[part], m, m, radius, sums, weights, SCALE, table)
        distance = np.minimum(np.arange(n)+1, np.arange(n, 0, -1))
        blend = np.minimum(1., 4*weights)*np.minimum(1., distance/(psola.HOP/2))
        voiced = np.divide(sums, weights, out=np.zeros(n), where=weights > 0)
        y[part] += blend*(voiced-y[part])
    return y


def residual(actual, expected):
    error = np.max(abs(actual-expected))
    if not error <= 1e-10:
        raise ArithmeticError("Fixed-plan replay or superposition failed")
    return error


def check_plan(x, runs, result):
    marks = [run.start+m for run in runs for m in run.marks]
    for observed in (result.analysis, result.synthesis, result.sources):
        if not np.array_equal(marks, observed):
            raise ArithmeticError("Incorrect fixed-plan marks")
    return residual(render(x, runs), result.samples)


def estimates(smoothed):
    if smoothed.shape != (14, 3):
        raise ValueError("Expected 14 steady triples")
    valid = smoothed[np.isfinite(smoothed).all(axis=1)]
    return np.median(valid[:, 2]) if len(valid) else np.nan, smoothed[:, 2]


def inspect(y, target):
    audio = y[STEADY:]
    fit, frames = origins.replay(audio)
    banks = motion.extract(audio, frames)
    counts = Counter()
    poles = {order: [] for order in ORDERS}
    for i, (frame, bank) in enumerate(zip(frames, banks, strict=True)):
        outcome = origins.diagnose(frame, target, fit.local[i], fit.measured[i],
                                   fit.smoothed[i])["F3"]
        for order in ORDERS:
            near = [z for z in bank[order] or () if abs(z.hz-target[2]) <= 100]
            if near:
                closest = min(near, key=lambda z: (abs(z.hz-target[2]), z.hz, z.bw))
                poles[order].append((any(z.admitted for z in near), closest.bw, closest.radius))
        union = bank["union"]
        admitted = motion.anchor(union, target[2]) is not None
        reason = outcome.reason
        if not outcome.final and not admitted:
            reason = motion.barrier(union, target[2], frame.periodic)
        counts[reason] += 1
        hz = fit.smoothed[i, 2]
        counts.update(dict(stable=any(abs(z.hz-target[2]) <= 100 for z in union or ()),
                           admitted=admitted, viable=outcome.feasible, local=outcome.local,
                           dp=outcome.dp, dp_gain=outcome.dp and not outcome.local,
                           dp_drop=outcome.local and not outcome.dp,
                           smooth_gain=outcome.final and not outcome.dp,
                           missing=not np.isfinite(hz),
                           wrong_high=not outcome.final and 3200 <= hz <= 3750))
    if sum(counts[k] for k in ("hit", *REASONS)) != len(frames):
        raise ArithmeticError("Unclassified frame")
    return estimates(fit.smoothed), counts, poles


def bands(y, target):
    p = energy.power(energy.spectra(y[STEADY:])[1])
    masks = (abs(energy.GRID-target) <= 100, (energy.GRID >= 3200) & (energy.GRID <= 3750))
    if np.any(masks[0] & masks[1]) or not all(m.any() for m in masks):
        raise ValueError("Expected separate target and high bands")
    return np.array([p[:, mask].mean(axis=1) for mask in masks])


@dataclass(frozen=True)
class Replay:
    samples: np.ndarray
    runs: tuple
    output: np.ndarray
    observed: tuple
    error: float


def paired(clean, noisy, target):
    dry, c, cc = clean.samples, clean.runs, clean.output
    mixture, n, nn = noisy.samples, noisy.runs, noisy.output
    cn, nc = render(dry, n), render(mixture, c)
    noise = mixture-dry
    noise_n = render(noise, n)
    linearity = max(residual(cc+render(noise, c), nc), residual(cn+noise_n, nn))
    cases = dict(cc=clean.observed, cn=estimates(track(cn[STEADY:]).smoothed),
                 nc=estimates(track(nc[STEADY:]).smoothed), nn=noisy.observed)
    counts = {}
    for index, prefix in enumerate(("signal_", "frame_")):
        hits = {k: abs(v[index]-target) <= 100 for k, v in cases.items()}
        hits.update(remove_noise=~hits["nn"] & hits["cn"],
                    replace_plan=~hits["nn"] & hits["nc"],
                    both_rescue=~hits["nn"] & hits["cn"] & hits["nc"])
        counts.update({prefix+k: int(np.sum(v)) for k, v in hits.items()})
    metrics = {}
    for name, y in (("cc", cc), ("cn", cn), ("nc", nc), ("nn", nn)):
        low, high = bands(y, target)
        metrics[name+"_high_target_db"] = energy.db(high, low)
    metrics["target_snr_db"], metrics["high_snr_db"] = energy.db(bands(cn, target),
                                                                 bands(noise_n, target))
    return counts, metrics, max(clean.error, noisy.error), linearity
