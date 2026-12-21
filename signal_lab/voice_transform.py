"""7.1: independent epoch spacing, time mapping and intra-grain spectral scale."""
from numbers import Real

import numpy as np

from . import psola

FS = psola.FS
RADIUS = 12


def _kernel(offsets, factor):
    """Tabulate windowed low-pass interpolation at fractional source offsets."""
    position = offsets*factor
    indices = np.floor(position).astype(int)[:, None] + np.arange(1-RADIUS, RADIUS+1)
    distance = indices-position[:, None]
    cutoff = min(1., 1./factor)
    angle = np.pi*cutoff*distance
    sinc = np.divide(np.sin(angle), angle, out=np.ones_like(angle), where=angle != 0)
    window = .5+.5*np.cos(np.pi*distance/RADIUS)
    return indices, cutoff*sinc*window


def _interpolate(x, indices, taps):
    # Restrict the filter to this voiced run, then restore unity gain at its edges.
    inside = (indices >= 0) & (indices < len(x))
    weights = taps*inside
    return (weights*x[np.clip(indices, 0, len(x)-1)]).sum(axis=1)/weights.sum(axis=1)


def _scaled_grain(x, source, dest, radius, sums, weights, factor, table):
    # The calendar stays fixed. Only the source coordinate inside this grain moves.
    offsets, indices, taps = table
    positions = offsets*factor
    valid = ((abs(positions) < radius) & (positions >= -source)
             & (positions <= len(x)-1-source) & (offsets >= -dest) & (offsets < len(sums)-dest))
    where = dest+offsets[valid]
    values = _interpolate(x, source+indices[valid], taps[valid])
    window = .5+.5*np.cos(np.pi*positions[valid]/radius)
    sums[where] += window*values
    weights[where] += window


def transform(samples, *, pitch=1., duration=1., formants=1.):
    """Return 8 kHz samples and acoustic marks. No reference parameters or labels."""
    if (not isinstance(formants, Real) or isinstance(formants, bool)
            or not .9 <= formants <= 1.1):
        raise ValueError("Formant scale must be between 0.90 and 1.10.")
    if formants == 1.:
        return psola.transform(samples, pitch=pitch, duration=duration)

    x = np.asarray(samples)
    if (x.ndim != 1 or not 320 <= x.size <= 30*FS or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all() or np.max(abs(x.astype(float, copy=False))) > 16):
        raise ValueError("Choose 40 ms to 30 s of finite mono audio at 8 kHz (peak <= 16).")
    if any(not isinstance(v, Real) or isinstance(v, bool) or not .8 <= v <= 1.25
           for v in (pitch, duration)):
        raise ValueError("Pitch and duration must be between 0.80 and 1.25.")
    pitch, duration, formants = map(float, (pitch, duration, formants))
    x = x.astype(float, copy=False)
    y = psola._regular(x, round(len(x)*duration), duration)
    analysis, synthesis, sources = [], [], []
    for start, stop, periods in psola._runs(x):
        marks = start+psola._epochs(x[start:stop], periods)
        if len(marks) < 2:
            continue
        analysis.extend(marks)
        left, right = round(start*duration), round(stop*duration)
        sums, weights = np.zeros(right-left), np.zeros(right-left)
        span = int(np.ceil(round(max(periods))/formants))
        offsets = np.arange(1-span, span)
        table = (offsets, *_kernel(offsets, formants))
        for source, dest in psola._schedule(marks, periods, start, right, pitch, duration):
            sources.append(source)
            synthesis.append(dest)
            _scaled_grain(x[start:stop], source-start, dest-left, round(periods[source-start]),
                          sums, weights, formants, table)
        # Same edge fade and regular fallback as 5.7, including uncovered samples.
        distance = np.minimum(np.arange(right-left)+1, np.arange(right-left, 0, -1))
        blend = np.minimum(1., 4*weights)*np.minimum(1., distance/(psola.HOP/2))
        voiced = np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0)
        y[left:right] += blend*(voiced-y[left:right])
    if not np.isfinite(y).all():
        raise ArithmeticError("Invalid transformed signal")
    return psola.Result(y, np.asarray(analysis, int), np.asarray(synthesis, int), np.asarray(sources, int))
