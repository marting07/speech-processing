"""6.1: offline spectral subtraction with an independent noise-only calibration."""
from dataclasses import dataclass

import numpy as np

from . import transforms as tr

FS, FRAME, HOP = 8000, 240, 80
BINS = FRAME//2 + 1
FLOOR = .10
ORDERS = {"magnitude": 1, "power": 2}


@dataclass(frozen=True)
class Estimate:
    samples: np.ndarray
    gain: np.ndarray  # one-sided amplitude gains, frames x 121


def _analyze(samples, minimum):
    x = np.asarray(samples)
    if (x.ndim != 1 or x.dtype.kind not in "iuf" or not minimum <= len(x) <= 30*FS
            or not np.isfinite(x).all() or np.max(abs(x.astype(float, copy=False))) > 16):
        raise ValueError(f"Expected {minimum} to {30*FS} finite mono samples at 8 kHz (peak <= 16).")
    return tr.stft(x, tr.window("Hamming", FRAME), HOP)


def _synthesize(spectrum, gain):
    # Mirror interior gains only. DC and Nyquist each occur once.
    full = np.concatenate((gain, gain[:, -2:0:-1]), axis=1)
    return tr.istft(tr.Spectrum(spectrum.bins*full, spectrum.weights, HOP, spectrum.length))


def apply_gain(samples, gain):
    """Apply an already estimated mask, without estimating a new noise profile."""
    spec = _analyze(samples, 1)
    g = np.asarray(gain)
    if (g.shape != (len(spec.bins), BINS) or g.dtype.kind not in "iuf"
            or not np.isfinite(g).all() or np.any(g < FLOOR) or np.any(g > 1)):
        raise ValueError("Invalid one-sided gain or frame count.")
    return _synthesize(spec, g)


def subtract(mixture, calibration, method="power"):
    """Estimate stationary noise from complete calibration frames, not speech."""
    if method not in ORDERS:
        raise ValueError("Choose magnitude or power subtraction.")
    order = ORDERS[method]
    mix = _analyze(mixture, 1)
    noise = _analyze(calibration, 400)
    centers = np.arange(len(noise.bins))*HOP
    valid = (centers >= FRAME//2) & (centers+FRAME//2 <= noise.length)
    background = np.mean(abs(noise.bins[valid, :BINS])**order, axis=0)
    observed = abs(mix.bins[:, :BINS])**order
    remaining = np.maximum(observed-background, 0.)
    ratio = np.divide(remaining, observed, out=np.ones_like(observed), where=observed > 0)
    gain = np.maximum(FLOOR, ratio**(1/order))
    return Estimate(_synthesize(mix, gain), gain)
