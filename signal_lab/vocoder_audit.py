"""5.4.1: read-only diagnostics on frozen LPC1 parameters and decoded arrays."""
from itertools import product

import numpy as np

from . import vocoder
from .robust_pitch import ESTIMATORS, track_robust

HOP = vocoder.HOP
PAIRS = tuple(a+b for a, b in product("SUV", repeat=2))


def states(p):
    return np.where(p.rms == 0, "S", np.where(p.hz > 0, "V", "U"))


def runs(mask):
    edges = np.diff(np.r_[0, np.asarray(mask, dtype=int), 0])
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def peak_diagnostics(x, p, result):
    """Compare effective gain to own-block gain, keeping raw synthesis fixed."""
    y = result.output
    raw_rms = vocoder.levels(result.raw)
    gains = p.rms/np.maximum(raw_rms, 1e-8)
    interpolated = np.interp(np.arange(p.length), p.centers, gains)
    if not np.array_equal(y, result.raw*interpolated):
        raise ArithmeticError("Interpolated gain reconstruction mismatch")
    local = np.abs(result.raw)*np.repeat(gains, HOP)[:p.length]
    values = np.abs(y)
    excess = values > 1
    lengths = runs(excess)
    i = int(np.argmax(values))
    block = i//HOP
    voiced = p.hz > 0
    changes = (np.flatnonzero(voiced[1:] != voiced[:-1])+1)*HOP
    silent = p.rms == 0
    levels = vocoder.levels(y)
    peak = dict(samples=len(x), exceeded=int(excess.sum()), runs=len(lengths),
                longest=int(lengths.max(initial=0)), peak=float(values[i]),
                input_over=bool(np.max(abs(x)) > 1), own_over=bool(local.max() > 1),
                silent=int(silent.sum()), silent_nonzero=int(np.sum(silent & (levels > 0))))
    if len(lengths):
        crest = abs(result.raw[i])/max(raw_rms[block], 1e-8)
        peak.update(state=states(p)[block], near=bool(np.any(abs(changes-i) <= HOP)),
                    target=p.rms[block], crest=crest, own_at_peak=local[i],
                    uplift=values[i]-local[i])
        if not np.isclose(crest*p.rms[block], local[i], atol=1e-12, rtol=1e-12):
            raise ArithmeticError("Peak decomposition mismatch")
    return peak


def transition_diagnostics(x, p, result):
    """Collect per-boundary differences. Never take differences across clips."""
    labels = states(p)
    pairs = np.char.add(labels[:-1], labels[1:])
    active = (p.rms[:-1] > 0) & (p.rms[1:] > 0)

    def jumps(samples):
        return np.abs(np.diff(samples)[HOP-1::HOP])

    def changes(samples):
        return np.diff(20*np.log10(np.maximum(vocoder.levels(samples), 1e-8)))

    original = changes(x)
    raw = np.abs(changes(result.raw)-original)
    corrected = np.abs(changes(result.output)-original)
    before, after = jumps(x), jumps(result.output)
    data = {}
    for pair in PAIRS:
        match = pairs == pair
        valid = match & active
        data[pair] = (before[match], after[match], raw[valid], corrected[valid])
    return data


def attack_diagnostics(x, clean, p, onset):
    """Remove paired dry vowel only. Retain the measured activity mask."""
    if onset % HOP or not 0 < onset <= len(x)-2*HOP or x.shape != clean.shape:
        raise ValueError("Expected matched signals with an aligned onset")
    cutoff = onset//HOP
    control = x.copy()
    control[onset:] -= clean[onset:]
    # Reproduce 5.4's pitch path, without recalculating its global RMS gate.
    pad = (320-HOP)//2
    padded = np.pad(control, (pad, pad+len(p.hz)*HOP-len(x)))
    track = track_robust(padded, vocoder.FS, frame_ms=40, hop_ms=10)
    hz = track.estimates[ESTIMATORS.index("Kalman")]
    counter = np.isfinite(hz[:cutoff]) & (p.rms[:cutoff] > 0)
    original = p.hz[:cutoff] > 0
    if not np.array_equal(original[:-2], counter[:-2]):
        raise ArithmeticError("Unexpected change outside the pitch look-ahead")
    return original, counter, p.hz[cutoff:cutoff+2] == 0
