"""5.5: full real cepstrum with side phase, and a separate source-filter codec."""
from dataclasses import dataclass
from struct import Struct

import numpy as np

from . import lpc_synthesis, robust_pitch, transforms as tr
from .glottal import impulses
from .sources import _noise

FS, FRAME, HOP, ORDER = 8000, 240, 80, 12
HEADER = Struct("<4sI")
MAX_SAMPLES = 30 * FS


@dataclass(frozen=True)
class Analysis:
    length: int
    cepstrum: np.ndarray
    unit_phase: np.ndarray
    rms: np.ndarray


@dataclass(frozen=True)
class Parameters:
    length: int
    coefficients: np.ndarray
    hz: np.ndarray
    rms: np.ndarray


def _count(n):
    return 1 + (n - 1 + HOP - 1) // HOP


def _spectrum(bins, length):
    return tr.Spectrum(bins, tr.window("Hamming", FRAME), HOP, length)


def _signal(samples):
    x = np.asarray(samples)
    if (x.ndim != 1 or not 0 < x.size <= MAX_SAMPLES or x.dtype.kind not in "ifu"
            or not np.isfinite(x).all() or np.max(abs(x.astype(float, copy=False))) > 16):
        raise ValueError("Expected finite mono PCM at 8 kHz, up to 30 seconds and peak 16.")
    return x.astype(float, copy=False)


def analyze(samples):
    """Symmetric real cepstrum of every centered frame, including the tail."""
    x = _signal(samples)
    bins = tr.stft(x, tr.window("Hamming", FRAME), HOP).bins
    magnitude = abs(bins)
    peak = magnitude.max(axis=1, keepdims=True)
    floor = np.maximum(peak * 1e-12, np.finfo(float).tiny)
    log_magnitude = np.log(np.maximum(magnitude, floor))
    log_magnitude[peak[:, 0] == 0] = 0.
    phase = np.divide(bins, magnitude, out=np.zeros_like(bins), where=magnitude > 0)
    # Parseval: RMS of the windowed frame, not of the unwindowed hop.
    rms = np.sqrt(np.sum(magnitude**2, axis=1)) / FRAME
    return Analysis(len(x), tr.ifft(log_magnitude).real, phase, rms)


def reconstruct(analysis):
    """Control only: retain original phase and the complete real cepstrum."""
    bins = np.exp(tr.fft(analysis.cepstrum).real) * analysis.unit_phase
    return tr.istft(_spectrum(bins, analysis.length))


def _coefficients(coefficients):
    c = np.asarray(coefficients)
    if (c.ndim != 2 or not len(c) or c.shape[1] != ORDER + 1
            or c.dtype.kind not in "ifu" or not np.isfinite(c).all()):
        raise ValueError("Invalid CEP1 envelope.")
    c = c.astype(float, copy=False)
    # The log range is <= log(1e12). Parseval bounds the non-DC energy
    # by the variance of these bounded values, even after truncation.
    if (np.any((c[:, 0] < -710) | (c[:, 0] > np.log(16 * FRAME)))
            or np.any(abs(c[:, 1:]) > 28)
            or np.any(2 * np.sum(c[:, 1:]**2, axis=1) > 191)):
        raise ValueError("Out-of-range CEP1 envelope.")
    return c


def minimum_phase(coefficients):
    """Causal lifter: retain DC, fold negative quefrencies onto positive ones."""
    c = _coefficients(coefficients)
    causal = np.zeros((len(c), FRAME))
    causal[:, 0] = c[:, 0]
    causal[:, 1:ORDER+1] = 2. * c[:, 1:]
    with np.errstate(over="raise", invalid="raise"):
        return np.exp(tr.fft(causal))


def _encode(x, analysis):
    # Center 40 ms pitch windows on the same grid as the 30 ms envelopes.
    last = (len(analysis.rms) - 1) * HOP
    padded = np.pad(x, (160, last + 160 - len(x)))
    track = robust_pitch.track_robust(padded, FS, frame_ms=40, hop_ms=10)
    hz = track.estimates[robust_pitch.ESTIMATORS.index("Kalman")]
    hz = np.where(np.isfinite(hz) & (analysis.rms > 0), np.clip(hz, 80, 500), 0.)
    rows = np.column_stack((analysis.cepstrum[:, :ORDER+1], hz, analysis.rms))
    return HEADER.pack(b"CEP1", len(x)) + rows.astype("<f8", copy=False).tobytes()


def encode(samples):
    x = _signal(samples)
    return _encode(x, analyze(x))


def unpack(data):
    if not isinstance(data, bytes) or len(data) < HEADER.size:
        raise ValueError("Expected a CEP1 packet.")
    magic, length = HEADER.unpack_from(data)
    fields = ORDER + 3
    if (magic != b"CEP1" or not 0 < length <= MAX_SAMPLES
            or len(data) != HEADER.size + _count(length) * fields * 8):
        raise ValueError("Invalid CEP1 header or length.")
    rows = np.frombuffer(data, dtype="<f8", offset=HEADER.size).reshape(-1, fields)
    c, hz, rms = rows[:, :-2], rows[:, -2], rows[:, -1]
    if (not np.isfinite(rows).all() or np.any((rms < 0) | (rms > 16))
            or np.any((hz != 0) & ((hz < 80) | (hz > 500) | (rms == 0)))):
        raise ValueError("Invalid CEP1 parameters.")
    return Parameters(length, _coefficients(c), hz, rms)


def _excitation(p):
    t = np.arange(p.length)
    centers = np.arange(len(p.hz)) * HOP
    voiced = p.hz > 0
    noise = _noise(p.length, 550001)
    if not voiced.any():
        return noise
    hz = np.interp(t, centers[voiced], p.hz[voiced])
    cycles = np.zeros(p.length)
    cycles[1:] = np.cumsum((hz[1:] + hz[:-1]) / (2 * FS))
    train = (impulses(cycles) - hz / FS) * np.sqrt(FS / hz)
    mix = np.interp(t, centers, voiced.astype(float))
    return np.sqrt(mix) * train + np.sqrt(1 - mix) * noise


def decode(data):
    """Resynthesize from CEP1 alone. There is no original phase or residual."""
    p = unpack(data)
    source = tr.stft(_excitation(p), tr.window("Hamming", FRAME), HOP)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        bins = source.bins * minimum_phase(p.coefficients)
        level = np.sqrt(np.sum(abs(bins)**2, axis=1)) / FRAME
        gain = np.divide(p.rms, level, out=np.zeros_like(level), where=level > 0)
        return tr.istft(_spectrum(bins * gain[:, None], p.length))


@dataclass(frozen=True)
class Comparison:
    analysis: Analysis
    packet: bytes
    control: np.ndarray
    synthetic: np.ndarray
    lpc: np.ndarray


def compare(samples):
    x = _signal(samples)
    a = analyze(x)
    data = _encode(x, a)
    lpc = lpc_synthesis.reconstruct(lpc_synthesis.analyze(x, FS))
    return Comparison(a, data, reconstruct(a), decode(data), lpc)
