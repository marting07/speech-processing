"""4.6.1: three offline formant strategies, with no reference inputs."""
from dataclasses import dataclass

import numpy as np

from .formant_adaptive import RADIUS, Trajectory, acoustic_weights, path
from .formant_tracking import _runs, smooth
from .multiorder import _pools
from .pole_models import fit_bank, prepare
from .vocal_tract import FS

METHODS = ("D", "E", "F")
BANDS = ((150, 1050), (500, 2800), (1700, 3500))


@dataclass(frozen=True)
class Strategies:
    times: np.ndarray
    variants: dict[str, Trajectory]
    # Diagnostics only on supported edges/frames, never across gaps.
    cuts: np.ndarray
    weights: np.ndarray
    disagree: np.ndarray
    local_wins: np.ndarray


def band_weights(magnitude):
    """Use the original FFT bin powers, not a new DC/Nyquist at each band edge."""
    bins = np.linspace(0, FS/2, magnitude.shape[1])
    columns = []
    for lo, hi in BANDS:
        selected = (lo <= bins) & (bins <= hi)
        columns.append(acoustic_weights(np.where(selected, magnitude, 0.)))
    return np.column_stack(columns)


def stable_blocks(weights):
    """Half-open spans within one gap-free run, including isolated frames."""
    start = 0
    for edge in np.flatnonzero(weights <= .5):
        yield start, edge+1
        start = edge+1
    yield start, len(weights)+1


def selective_path(block, weights):
    """Exact min-sum DP with a separate edge cost for each formant position."""
    weights = np.asarray(weights, float)
    if (not block or any(p is None for p in block) or weights.shape != (len(block)-1, 3)
            or not np.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any()):
        raise ValueError("Expected three bounded weights per edge in one valid run")
    parents = []
    for i, p in enumerate(block):
        local = p.consensus[p.triples, np.arange(3)].sum(axis=1)
        if i == 0:
            cost = local
            continue
        prev = block[i-1]
        w = weights[i-1]
        # No predecessor can recover a deficit larger than the maximum edge cost.
        keep = np.flatnonzero(cost <= cost.min()+3*w.sum())
        old = prev.triples[keep]
        jump = np.minimum(abs(prev.hz[:, None]-p.hz[None, :])/150., 3.)
        scores = np.broadcast_to(cost[keep, None], (len(keep), len(local))).copy()
        for k in range(3):
            scores += w[k]*jump[old[:, k, None], p.triples[None, :, k]]
        winner = scores.argmin(axis=0)
        parents.append(keep[winner])
        cost = local+scores[winner, np.arange(len(local))]
    state = cost.argmin()
    picks = np.empty((len(block), 3), int)
    for i in reversed(range(len(block))):
        picks[i] = block[i].triples[state]
        if i:
            state = parents[i-1][state]
    return picks


def vote(block, local, global_path):
    """Compare local evidence in the same three frames for both hypotheses."""
    def evidence(picks):
        scores = np.array([p.consensus[pick, np.arange(3)].sum()
                           for p, pick in zip(block, picks, strict=True)])
        total = scores.copy()
        total[1:] += scores[:-1]
        total[:-1] += scores[1:]
        return total

    different = (local != global_path).any(axis=1)
    wins = different & (evidence(local) < evidence(global_path))
    return np.where(wins[:, None], local, global_path), different, wins


def assign(result, start, block, picks, dt):
    end = start+len(block)
    hz = np.array([p.hz[j] for p, j in zip(block, picks, strict=True)])
    bw = np.array([p.bw[j] for p, j in zip(block, picks, strict=True)])
    result.measured[start:end] = hz
    result.smoothed[start:end] = smooth(hz, bw, dt)


def estimate(panel, pools):
    n = len(pools)
    if len(panel.times) != n or len(panel.magnitude) != n:
        raise ValueError("Misaligned candidate and spectral frames")
    output = {key: Trajectory(np.full((n, 3), np.nan), np.full((n, 3), np.nan))
              for key in METHODS}
    signal_weights = acoustic_weights(panel.magnitude)
    selective = band_weights(panel.magnitude)
    weights = np.full_like(selective, np.nan)
    cuts = np.zeros(len(weights), bool)
    different = np.zeros(n, bool)
    wins = np.zeros(n, bool)
    for start, stop in _runs([p is not None for p in pools]):
        block = pools[start:stop]
        edges = slice(start, stop-1)
        ones = np.ones(len(block)-1)
        cuts[edges] = signal_weights[edges] <= .5
        for lo, hi in stable_blocks(signal_weights[edges]):
            picks = path(block[lo:hi], ones[lo:hi-1])
            assign(output["D"], start+lo, block[lo:hi], picks, panel.dt)
        weights[edges] = selective[edges]
        picks = selective_path(block, weights[edges])
        assign(output["E"], start, block, picks, panel.dt)

        # Preserve pole indices (and bandwidths) even for equal frequencies.
        global_path = path(block, ones)
        local = np.empty_like(global_path)
        for i in range(len(block)):
            lo, hi = max(0, i-RADIUS), min(len(block), i+RADIUS+1)
            local[i] = path(block[lo:hi], ones[lo:hi-1])[i-lo]
        picks, different[start:stop], wins[start:stop] = vote(block, local, global_path)
        assign(output["F"], start, block, picks, panel.dt)
    return Strategies(panel.times, output, cuts, weights, different, wins)


def track(samples, fs=FS):
    panel = prepare(samples, fs)
    return estimate(panel, _pools(panel, fit_bank(panel, "Burg")))
