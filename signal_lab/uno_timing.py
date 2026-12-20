"""Stage 4.3.2: diagnostic traces only. No LPC or phonetic classification."""
from dataclasses import dataclass

import numpy as np

from .pitch import _curves
from .transforms import fft, window
from .vowel_space import FRAME, FS, HOP, nucleus

MS = FS // 1000


@dataclass(frozen=True)
class Search:
    centers: np.ndarray
    eligible: np.ndarray
    scores: np.ndarray
    midpoint: float | None
    selected: int | None
    mean_energy: np.ndarray
    unrestricted_count: int
    max_voiced_run: int


def replay(x):
    """Expose the candidates discarded by the frozen first-half localizer."""
    expected = nucleus(x, "first")
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = (frames**2).mean(axis=1)
    periods = _curves(frames, 100)[0][:, 16:].max(axis=1)
    active = (energy >= .01 * energy.max()) & (energy.max() >= 1e-8)
    centers = np.arange(2, len(frames)-2) * (HOP // MS) + FRAME // (2*MS)
    eligible = np.lib.stride_tricks.sliding_window_view(active & (periods >= .5), 5).all(1)
    unrestricted_count = int(eligible.sum())
    breaks = np.flatnonzero(np.r_[True, ~(active & (periods >= .5)), True])
    max_run = int(np.diff(breaks).max()-1)
    scores = np.lib.stride_tricks.sliding_window_view(energy * periods, 5).mean(1)
    midpoint = None
    if active.any():
        first, last = np.flatnonzero(active)[[0, -1]]
        midpoint = ((first + last) * HOP + FRAME) / (2 * MS)
        eligible &= centers <= midpoint
    selected = None
    if eligible.any():
        selected = int(centers[np.where(eligible, scores, -np.inf).argmax()])
    actual = None if selected is None else ((selected-35)*MS, (selected+35)*MS)
    if actual != expected:
        raise RuntimeError("Diagnostic replay disagrees with the frozen localizer")
    return Search(centers, eligible, scores, midpoint, selected,
                  np.lib.stride_tricks.sliding_window_view(energy, 5).mean(1),
                  unrestricted_count, max_run)


def alignment(search, start, end):
    """Half-open, in ms. A candidate is compared by its center, not full extent."""
    if not 0 <= start < end:
        raise ValueError("Invalid reference interval")
    inside = (start <= search.centers) & (search.centers < end)
    feasible = inside & search.eligible
    result = dict(duration_ms=end-start, eligible_inside=int(feasible.sum()),
                  loss_reason="no_candidate", offset_ms=None, overlap_ms=None,
                  relative_score=None)
    if search.selected is None:
        return result
    c = search.selected
    result.update(offset_ms=c-(start+end)/2,
                  overlap_ms=max(0, min(end, c+35)-max(start, c-35)))
    if feasible.any():
        best = np.where(feasible, search.scores, -np.inf).argmax()
        winner = np.where(search.eligible, search.scores, -np.inf).argmax()
        # score = mean(E) * sum(E*p)/sum(E), exactly, including covariance.
        ratio = search.mean_energy[best] / search.mean_energy[winner]
        result["relative_score"] = float(search.scores[best] / search.scores[winner])
        result["energy_advantage_db"] = float(-10*np.log10(ratio))
        result["periodicity_advantage_db"] = float(10*np.log10(ratio/result["relative_score"]))
        result["loss_reason"] = "inside" if start <= c < end else "ranking"
    return result


def onset(x):
    """Separate file-edge activity from a rapid energy rise after a quiet lead."""
    blocks = np.lib.stride_tricks.sliding_window_view(x, 2*MS)[::MS]
    power = (blocks**2).mean(axis=1)
    if power.max() < 1e-8:
        return dict(onset_ms=None, rise_ms=None, edge_active=False, quiet_lead=False)
    power /= power.max()
    # Require at least three consecutive active positions, not one impulse.
    active = np.lib.stride_tricks.sliding_window_view(power >= .01, 3).all(1)
    if not active.any():
        return dict(onset_ms=None, rise_ms=None, edge_active=False, quiet_lead=False)
    t = int(np.flatnonzero(active)[0])
    strong = np.flatnonzero(power[t:] >= 10**(-.6))
    return dict(onset_ms=t, rise_ms=int(strong[0]) if strong.size else None,
                edge_active=t < 5, quiet_lead=t >= 25 and bool(np.all(power[t-25:t-5] < 1e-6)))


@dataclass(frozen=True)
class Profile:
    times: np.ndarray
    level: np.ndarray
    ratio: np.ndarray
    valley: int | None
    depth: float | None


def transitions(x):
    """Find a relative mid-band dip between two periodic flanks, if present."""
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::2*MS]
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = (frames**2).mean(axis=1)
    level = 10*np.log10(np.maximum(energy/max(energy.max(), 1e-16), 1e-10))
    ac = _curves(frames, 100)[0][:, 16:].max(axis=1)
    periodic = (level >= -20) & (ac >= .5) & (energy.max() >= 1e-8)
    power = abs(fft(np.pad(frames*window("Hamming", FRAME), ((0, 0), (0, 16)))))**2
    hz = np.arange(256) * FS / 256

    def band(lo, hi):
        return power[:, (hz >= lo) & (hz < hi)].sum(axis=1) + 1e-18

    ratio = 10*np.log10(band(700, 3000)/band(100, 700))
    times = 15 + np.arange(len(frames))*2
    # Fixed 40 ms flanks, with a continuous periodic path across the dip.
    idx = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(periodic, 41).all(1))+20
    if not idx.size:
        return Profile(times, level, ratio, None, None)
    depth = np.minimum(ratio[idx-20], ratio[idx+20]) - ratio[idx]
    best = int(depth.argmax())
    valley = int(times[idx[best]]) if depth[best] >= 6 else None
    return Profile(times, level, ratio, valley, float(depth[best]))
