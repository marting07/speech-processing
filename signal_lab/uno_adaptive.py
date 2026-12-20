"""Experimental first-vowel window search. All returned bounds are in ms."""
from dataclasses import dataclass

import numpy as np

from .pitch import _curves
from .transforms import fft, window
from .vowel_space import FRAME, FS, HOP, nucleus

METHODS = ("original", "log", "early", "stable", "adaptive", "fixed50", "fixed60")


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    score: float

    @property
    def center(self):
        return (self.start + self.end) // 2


def spectral_change(frames):
    """Total variation between adjacent, level-normalized power spectra."""
    tapered = frames * window("Hamming", FRAME)
    bins = fft(np.pad(tapered, ((0, 0), (0, 256-FRAME))))[:, :128]
    bands = (abs(bins)**2).reshape(len(frames), 16, 8).sum(axis=2)
    power = bands.sum(axis=1, keepdims=True)
    distribution = np.divide(bands, power, out=np.zeros_like(bands), where=power > 0)
    return .5 * np.abs(np.diff(distribution, axis=0)).sum(axis=1)


def choose_duration(candidates):
    available = [c for c in candidates if c is not None]
    if not available:
        return None
    minimum = .95 * max(c.score for c in available)
    return max((c for c in available if c.score >= minimum), key=lambda c: c.end-c.start)


def best(starts, duration, scores):
    if not len(starts):
        return None
    i = scores.argmax()
    start = int(starts[i])
    return Candidate(start, start+duration, float(scores[i]))


def localize(samples):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite mono signal at 8 kHz")
    out = dict.fromkeys(METHODS)
    if len(x) < FRAME + 2*HOP:
        return out
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = (frames**2).mean(axis=1)
    if energy.max() < 1e-8:
        return out
    p = _curves(frames, 100)[0][:, 16:].max(axis=1)
    floor = .01 * energy.max()
    first, last = np.flatnonzero(energy >= floor)[[0, -1]]
    voiced = (energy >= floor) & (p >= .5)
    sliding = np.lib.stride_tricks.sliding_window_view
    for size, name in ((3, "fixed50"), (4, "fixed60"), (5, "original")):
        if len(frames) < size:
            continue
        ids = np.flatnonzero(sliding(voiced, size).all(axis=1))
        # Doubled indices preserve half-frame centers for even window sizes.
        ids = ids[2*ids + size-1 <= first+last]
        starts = ids * HOP * 1000 // FS
        duration = (FRAME + (size-1)*HOP) * 1000 // FS
        scores = sliding(energy*p, size)[ids].mean(axis=1)
        out[name] = best(starts, duration, scores)
        if size == 5 and len(ids):
            compressed = sliding(np.log1p(energy/floor)*p, size)[ids].mean(axis=1)
            early = scores * np.exp2(-(starts-starts[0])/100.)
            change = sliding(spectral_change(frames), size-1)[ids].mean(axis=1)
            out["log"] = best(starts, duration, compressed)
            out["early"] = best(starts, duration, early)
            out["stable"] = best(starts, duration, scores*(1-change))
    out["adaptive"] = choose_duration([out[m] for m in ("original", "fixed60", "fixed50")])
    return out


def check_baseline(x, result):
    c = result["original"]
    bounds = None if c is None else (c.start*FS//1000, c.end*FS//1000)
    if bounds != nucleus(x, "first"):
        raise RuntimeError("Baseline differs from the frozen first-half localizer")
