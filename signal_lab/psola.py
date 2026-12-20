"""5.7: time-domain pitch-synchronous overlap-add at 8 kHz."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .robust_pitch import ESTIMATORS, track_robust

FS, HOP = 8000, 80


@dataclass(frozen=True)
class Result:
    samples: np.ndarray
    analysis: np.ndarray
    synthesis: np.ndarray
    sources: np.ndarray  # input sample chosen for each output mark


def _runs(x):
    # Symmetric extension keeps the first and last periods observable.
    tracks = track_robust(np.pad(x, (160, 159), mode="symmetric"), FS, 40, 10)
    hz = tracks.estimates[ESTIMATORS.index("Kalman")]
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(hz), False]))
    for i, j in edges.reshape(-1, 2):
        if j-i < 2:
            continue
        start = max(0, i*HOP-HOP//2)
        end = len(x) if j == len(hz) else j*HOP-HOP//2
        grid = np.arange(i, j)*HOP
        period = np.interp(np.arange(start, end), grid, FS/np.clip(hz[i:j], 80, 500))
        yield start, end, period


def _epochs(x, periods):
    """Follow peaks of the anchor's polarity, one local cycle at a time."""
    centered = x - x.mean()
    anchor = int(np.argmax(abs(centered)))
    peaks = centered if centered[anchor] >= 0 else -centered

    def follow(direction):
        mark = anchor
        while True:
            width = periods[mark]
            prediction = mark + direction*width
            left = max(0, round(prediction-.16*width))
            right = min(len(x), round(prediction+.16*width)+1)
            if left >= right:
                return
            mark = left + int(np.argmax(peaks[left:right]))
            yield mark

    return np.array([*reversed(list(follow(-1))), anchor, *follow(1)], dtype=int)


def _grain(x, source, dest, radius, sums, weights):
    # Truncate the support, never wrap an edge sample to the opposite end.
    left = max(-radius+1, -dest, -source)
    right = min(radius, len(sums)-dest, len(x)-source)
    window = .5 + .5*np.cos(np.pi*np.arange(left, right)/radius)
    where = slice(dest+left, dest+right)
    sums[where] += window*x[source+left:source+right]
    weights[where] += window


def _regular(x, size, duration):
    """Fixed-hop unvoiced path. Map centers, not individual samples."""
    sums, weights = np.zeros(size), np.zeros(size)
    for dest in range(0, size-1, HOP):
        _grain(x, min(len(x)-1, round(dest/duration)), dest, HOP, sums, weights)
    _grain(x, len(x)-1, size-1, HOP, sums, weights)
    if np.any(weights <= 0):
        raise ArithmeticError("Uncovered output sample")
    return sums/weights


def _schedule(marks, periods, start, end, pitch, duration):
    if pitch == duration == 1:
        yield from zip(marks, marks)
        return
    # Accumulate fractional periods to avoid systematic rounding drift.
    t = float(marks[0])*duration
    while round(t) < end:
        position = t/duration
        index = np.searchsorted(marks, position)
        if index == len(marks) or (index and position-marks[index-1] <= marks[index]-position):
            index -= 1
        yield marks[index], round(t)
        t += periods[min(len(periods)-1, max(0, round(position)-start))]/pitch


def transform(samples, *, pitch=1., duration=1.):
    """Pitch and duration are independent ratios; no resampling or peak scaling."""
    x = np.asarray(samples)
    if (x.ndim != 1 or not 320 <= x.size <= 30*FS or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all() or np.max(abs(x.astype(float, copy=False))) > 16):
        raise ValueError("Choose 40 ms to 30 s of finite mono audio at 8 kHz (peak <= 16).")
    for ratio in (pitch, duration):
        if not isinstance(ratio, Real) or isinstance(ratio, bool) or not .8 <= ratio <= 1.25:
            raise ValueError("Pitch and duration must be between 0.8 and 1.25.")
    x = x.astype(float, copy=False)
    duration, pitch = float(duration), float(pitch)
    y = _regular(x, round(len(x)*duration), duration)
    analysis, synthesis, sources = [], [], []
    for start, stop, periods in _runs(x):
        marks = start + _epochs(x[start:stop], periods)
        if len(marks) < 2:
            continue
        analysis.extend(marks)
        a, b = round(start*duration), round(stop*duration)
        sums, weights = np.zeros(b-a), np.zeros(b-a)
        for source, dest in _schedule(marks, periods, start, b, pitch, duration):
            sources.append(source)
            synthesis.append(dest)
            _grain(x[start:stop], source-start, dest-a, round(periods[source-start]),
                   sums, weights)
        # Fade to regular OLA at boundaries and wherever grain support runs out.
        distance = np.minimum(np.arange(b-a)+1, np.arange(b-a, 0, -1))
        fade = np.minimum(1., distance/(HOP/2))
        blend = np.minimum(1., weights*4)*fade
        voiced = np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0)
        y[a:b] += blend*(voiced-y[a:b])
    return Result(y, np.asarray(analysis, int), np.asarray(synthesis, int), np.asarray(sources, int))
