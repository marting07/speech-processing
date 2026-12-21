"""7.2: waveform diagnostics only. No pitch, formant or class labels."""
import numpy as np

from .controlled_speech import FS
from .transforms import fft, window

FRAME, HOP, NFFT = 240, 80, 512
GRID = np.arange(NFFT//2+1)*FS/NFFT
BAND = (GRID >= 150) & (GRID <= 3400)
WEIGHTS = np.maximum(0., 1.-abs(GRID[:, None]-GRID)/200.)
WEIGHTS /= WEIGHTS.sum(axis=1, keepdims=True)


def envelope(samples):
    """Relative dB after temporal power averaging and triangular smoothing."""
    x = np.asarray(samples)
    if x.ndim != 1 or len(x) < FRAME or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Expected at least one frame of finite mono audio")
    indices = np.arange(0, len(x)-FRAME+1, HOP)[:, None]+np.arange(FRAME)
    frames = x[indices].astype(float)
    frames -= frames.mean(axis=1, keepdims=True)
    centered = frames*window("Hamming", FRAME)
    spectrum = fft(np.pad(centered, ((0, 0), (0, NFFT-FRAME))))[:, :len(GRID)]
    power = WEIGHTS @ (abs(spectrum)**2).mean(axis=0)
    if not np.isfinite(power).all() or power.max() <= 0:
        raise ValueError("Undefined spectral shape")
    return 10*np.log10(np.maximum(power/power.max(), 1e-8))


def shape(curve, scale=1.):
    """Sample at output frequency / scale on the same interior band for all routes."""
    if curve.shape != GRID.shape or not np.isfinite(curve).all() or not .9 <= scale <= 1.1:
        raise ValueError("Invalid spectral reference or formant scale")
    position = np.flatnonzero(BAND)/scale
    left = np.floor(position).astype(int)
    values = curve[left]+(position-left)*(curve[left+1]-curve[left])
    return values-values.mean()


def distance(a, b):
    return float(np.sqrt(np.mean((a-b)**2)))


def normalized_jump(voiced):
    """A discontinuity indicator, not a perceptual distortion score."""
    x = np.asarray(voiced, float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not np.any(x):
        raise ValueError("Expected a finite nonsilent interval")
    return float(abs(np.diff(x)).max()/np.sqrt(np.mean(x*x)))
