"""5.6: classical alternating projections using the laboratory STFT pair."""
from dataclasses import dataclass

import numpy as np

from . import transforms as tr
from .sources import _noise

FS, FRAME, HOP = 8000, 240, 80
BINS = FRAME // 2 + 1
STEPS = (0, 1, 4, 8, 16, 32)
MAX_LENGTH = 30 * FS


@dataclass(frozen=True)
class Recovery:
    errors: np.ndarray
    snapshots: dict[int, np.ndarray]


def magnitude(samples):
    """Only nonnegative frequencies cross the analysis/reconstruction boundary."""
    x = np.asarray(samples)
    if (x.ndim != 1 or not 0 < x.size <= MAX_LENGTH or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()):
        raise ValueError("Expected up to 30 seconds of finite mono audio at 8 kHz.")
    return abs(tr.stft(x, tr.window("Hamming", FRAME), HOP).bins[:, :BINS])


def _power(values):
    # Negative frequencies repeat the interior bins, but not DC or Nyquist.
    return np.sum(values[:, 0]**2 + values[:, -1]**2) + 2*np.sum(values[:, 1:-1]**2)


def relative_error(target, measured):
    """Relative magnitude error over the full spectrum; silent target and output give 0."""
    if target.shape != measured.shape:
        raise ValueError("Mismatched spectrograms.")
    scale = target.max()
    if not scale:
        if np.any(measured):
            raise ValueError("Nonzero output for a silent target.")
        return 0.
    return float(np.sqrt(_power((measured-target)/scale) / _power(target/scale)))


def _project(bins, target):
    positive = bins[:, :BINS].copy()
    positive[:, 0] = positive[:, 0].real
    positive[:, -1] = positive[:, -1].real
    size = abs(positive)
    phase = np.divide(positive, size, out=np.ones_like(positive), where=size > 0)
    constrained = target * phase
    return np.concatenate((constrained, constrained[:, -2:0:-1].conj()), axis=1)


def recover(magnitudes, length, *, iterations=32):
    """GL0 uses noise phase. Each further step reuses only the reconstructed STFT."""
    if (not isinstance(length, (int, np.integer)) or isinstance(length, bool)
            or not 1 <= length <= MAX_LENGTH or type(iterations) is not int
            or not 0 <= iterations <= STEPS[-1]):
        raise ValueError("Expected a valid sample count and 0 to 32 iterations.")
    length = int(length)
    target = np.asarray(magnitudes)
    frames = 1 + (length - 1 + HOP - 1) // HOP
    if (target.shape != (frames, BINS) or target.dtype.kind not in "iuf"
            or not np.isfinite(target).all() or np.any(target < 0)
            or np.any(target > FRAME * 16)):
        raise ValueError("Expected 121 finite linear magnitudes per centered 8 kHz frame.")
    target = target.astype(float, copy=False)
    weights = tr.window("Hamming", FRAME)
    bins = tr.stft(_noise(length, 560001), weights, HOP).bins
    errors = np.empty(iterations + 1)
    snapshots = {}
    for step in range(iterations + 1):
        projected = _project(bins, target)
        y = tr.istft(tr.Spectrum(projected, weights, HOP, length))
        bins = tr.stft(y, weights, HOP).bins
        errors[step] = relative_error(target, abs(bins[:, :BINS]))
        if step in STEPS or step == iterations:
            snapshots[step] = y
    return Recovery(errors, snapshots)
