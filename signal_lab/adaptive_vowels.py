"""4.4: audio-only experimental first-vowel selection on the frozen 70 ms grid."""
from math import log10
from statistics import fmean

import numpy as np

from .pitch import _curves
from .uno_adaptive import Candidate
from .vowel_regression import candidates, frames

BASES = ("B", "B2", "B3")
METHODS = BASES + ("T", "E", "C")


def temporal(grid):
    """Reduce B2's time bias when acoustic support peaks later."""
    acoustic = {}
    for center, row in grid.items():
        energy, periodicity, _, _ = row["factors"]["B"]
        acoustic[center] = energy * periodicity
    weight = acoustic[min(grid)] / max(acoustic.values())
    values = {}
    for center, row in grid.items():
        _, _, priority, score = row["factors"]["B2"]
        values[center] = score * priority**(weight-1)
    return values


def compression(grid, x):
    """Use a single exponent for the clip so candidate scores have common units."""
    quality = fmean(row["p"]*(1-row["change"]) for row in grid.values())
    exponent = 1 - .75*min(1., max(0., quality))
    f = frames(x)
    energy = (f**2).mean(axis=1)
    # Recover p on the same frames, without selecting a pitch or a new grid.
    periodicity = _curves(f, 100)[0][:, 16:].max(axis=1)
    level = np.power(energy, exponent)*periodicity
    values = {}
    for center, row in grid.items():
        first = (center-35)//10
        values[center] = float(level[first:first+5].mean())*row["factors"]["B"][2]
    return values


def consensus(grid, winners):
    """Average relative margins in dB only at the proposed centers."""
    proposed = {winners[m].center for m in BASES}
    return {c: fmean(10*log10(grid[c]["factors"][m][-1]/winners[m].score)
                     for m in BASES) for c in proposed}


def choose(values):
    c = max(sorted(values), key=values.get)
    return Candidate(c-35, c+35, values[c])


def locate(samples):
    """Return reference and experimental windows in ms. Input: mono 8 kHz."""
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples at 8 kHz")
    grid, winners = candidates(x)
    if not grid:
        return dict.fromkeys(METHODS)
    result = {m: winners[m] for m in BASES}
    result.update(T=choose(temporal(grid)), E=choose(compression(grid, x)),
                  C=choose(consensus(grid, winners)))
    return result
