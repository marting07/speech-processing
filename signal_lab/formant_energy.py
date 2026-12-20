"""4.7.3: diagnostic spectral measurements on paired synthetic signals."""
import numpy as np

from .transforms import fft, window
from .vowel_space import FRAME, FS, HOP

GRID = np.arange(FRAME//2+1)*FS/FRAME
BANDS = ("full", "high", "F1", "F2", "F3")


def spectra(audio):
    """Complex DFT on the unfiltered and frozen grids, without changing audio."""
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < FRAME or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples covering at least one frame")
    signals = np.stack((x, x))
    signals[1, 1:] -= .97*x[:-1]
    indices = np.arange(0, len(x)-FRAME+1, HOP)[:, None]+np.arange(FRAME)
    frames = signals[:, indices]
    frames -= frames.mean(axis=-1, keepdims=True)
    return fft(frames*window("Hamming", FRAME))[..., :len(GRID)]


def power(z):
    """Bin energies summing to time-domain energy after centering/windowing."""
    p = abs(z)**2/FRAME
    p[..., 1:-1] *= 2
    return p


def db(a, b):
    if np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("Undefined decibel ratio")
    return 10*np.log10(a/b)


def shape(p, offset):
    core = abs(offset) <= 100
    lower = (offset >= -300) & (offset < -100)
    upper = (offset > 100) & (offset <= 300)
    if not all(mask.any(axis=-1).all() for mask in (core, lower, upper)):
        raise ValueError("Incomplete spectral neighborhood")

    def mean(mask):
        return (p*mask).sum(axis=-1)/mask.sum(axis=-1)

    contrast = db((p*core).max(axis=-1), mean(lower | upper))
    tilt = db(mean(upper), mean(lower))
    return contrast, tilt


def measure(clean, mixture, reference, indices, magnitude):
    """Separate components before squaring; no assumption of zero cross term."""
    if clean.shape != mixture.shape or len(reference) != clean.shape[1]:
        raise ValueError("Mismatched spectra")
    if not np.allclose(abs(mixture[1]), magnitude, rtol=1e-10, atol=1e-11):
        raise ValueError("Magnitude differs from frozen 4.5")
    targets = reference[indices]
    if not np.isfinite(targets).all():
        raise ValueError("Missing reference")
    sig = power(clean[:, indices])
    noise = power((mixture-clean)[:, indices])
    mix = power(mixture[:, indices])
    metrics = {}
    for j, name in enumerate(BANDS):
        if j < 2:
            mask = GRID >= (2000 if j else 0)
        else:
            offset = GRID-targets[:, j-2, None]
            mask = abs(offset) <= 100
        s, n = (sig*mask).sum(axis=-1), (noise*mask).sum(axis=-1)
        raw, pre = db(s, n)
        values = dict(raw_snr=raw, pre_snr=pre, snr_change=pre-raw,
                      signal_gain=db(s[1], s[0]), noise_gain=db(n[1], n[0]))
        if name in ("F2", "F3"):
            for tag, spectrum in (("clean", sig), ("mix", mix)):
                contrast, tilt = shape(spectrum, offset)
                for k, stage in enumerate(("raw", "pre")):
                    values[f"{stage}_{tag}_contrast"] = contrast[k]
                    values[f"{stage}_{tag}_tilt"] = tilt[k]
        metrics[name] = values
    return metrics


def correlation(x, y):
    """Pearson coefficient; leave undefined quantities blank in the tables."""
    if len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid correlation inputs")
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    a, b = x-np.mean(x), y-np.mean(y)
    return float((a @ b)/np.sqrt((a @ a)*(b @ b)))
