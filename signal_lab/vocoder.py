"""5.4: parameter-only LPC vocoder, offline 8 kHz profile."""
from dataclasses import dataclass
from struct import Struct

import numpy as np

from .glottal import rosenberg
from .lpc_synthesis import Excitation, analyze, reconstruct
from .robust_pitch import ESTIMATORS, track_robust
from .sources import _noise

FS, HOP, ORDER = 8000, 80, 12
HEADER = Struct("<4sI")
MAGIC = b"LPC1"
FIELDS = ORDER + 2
MAX_LENGTH = 30*FS


@dataclass(frozen=True)
class Parameters:
    length: int
    reflections: np.ndarray
    hz: np.ndarray
    rms: np.ndarray

    @property
    def centers(self):
        starts = np.arange(0, self.length, HOP)
        return starts + (np.minimum(HOP, self.length-starts)-1)/2


@dataclass(frozen=True)
class Synthesis:
    excitation: np.ndarray
    raw: np.ndarray
    output: np.ndarray


def levels(x):
    starts = np.arange(0, len(x), HOP)
    sizes = np.minimum(HOP, len(x)-starts)
    return np.sqrt(np.add.reduceat(x*x, starts)/sizes)


def encode(samples):
    """Encode mono 8 kHz samples. No reference frequency or boundary input."""
    x = np.asarray(samples)
    if (x.ndim != 1 or x.dtype.kind not in "fiu" or not 0 < x.size <= MAX_LENGTH
            or not np.isfinite(x).all() or np.max(np.abs(x.astype(float))) > 16):
        raise ValueError("Expected finite mono audio up to 30 seconds at 8 kHz.")
    x = x.astype(float, copy=False)
    bank = analyze(x, FS).reflections
    rms = levels(x)
    rms[rms <= max(1e-6, rms.max()*10**(-50/20))] = 0
    # Center a 40 ms pitch window on each 10 ms block, including the tail.
    padding = (320-HOP)//2
    padded = np.pad(x, (padding, padding+len(rms)*HOP-len(x)))
    track = track_robust(padded, FS, frame_ms=40, hop_ms=10)
    hz = track.estimates[ESTIMATORS.index("Kalman")]
    hz = np.where(np.isfinite(hz) & (rms > 0), np.clip(hz, 80, 500), 0.)
    rows = np.column_stack((bank, hz, rms)).astype("<f8", copy=False)
    return HEADER.pack(MAGIC, len(x)) + rows.tobytes()


def unpack(data):
    if not isinstance(data, bytes) or len(data) < HEADER.size:
        raise ValueError("Expected an LPC1 byte packet.")
    magic, length = HEADER.unpack_from(data)
    n = (length+HOP-1)//HOP
    if (magic != MAGIC or not 0 < length <= MAX_LENGTH
            or len(data) != HEADER.size + n*FIELDS*8):
        raise ValueError("Invalid LPC1 header or length.")
    rows = np.frombuffer(data, dtype="<f8", offset=HEADER.size).reshape(n, FIELDS)
    bank, hz, rms = rows[:, :ORDER], rows[:, ORDER], rows[:, ORDER+1]
    if (not np.isfinite(rows).all() or np.any(np.abs(bank) >= 1)
            or np.any((rms < 0) | (rms > 16))
            or np.any((hz != 0) & ((hz < 80) | (hz > 500) | (rms == 0)))):
        raise ValueError("Invalid LPC1 parameters.")
    return Parameters(length, bank, hz, rms)


def _excite(p, t):
    centers = p.centers
    voiced = p.hz > 0
    noise = _noise(p.length, 540001)
    envelope = np.interp(t, centers, p.rms)
    if not voiced.any():
        return envelope*noise

    # The oscillator runs through unvoiced gaps, but the crossfade masks it.
    freq = np.interp(t, centers[voiced], p.hz[voiced])
    phase = np.zeros(p.length)
    phase[1:] = np.cumsum((freq[:-1]+freq[1:])/(2*FS))
    flow = rosenberg(phase % 1)
    # Unit RMS approximation from the integral of squared flow derivative.
    pulse = np.diff(flow, prepend=0.) * FS/(freq*np.pi*np.sqrt(15/16))
    balance = np.interp(t, centers, voiced.astype(float))
    return envelope*(np.sqrt(balance)*pulse + np.sqrt(1-balance)*noise)


def decode(data):
    """Synthesize from the byte packet only; no residual or original samples."""
    p = unpack(data)
    t = np.arange(p.length)
    excitation = _excite(p, t)
    with np.errstate(over="raise", invalid="raise"):
        raw = reconstruct(Excitation(excitation, p.reflections, HOP, .97))
        gains = p.rms / np.maximum(levels(raw), 1e-8)
        output = raw*np.interp(t, p.centers, gains)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite vocoder output.")
    return Synthesis(excitation, raw, output)
