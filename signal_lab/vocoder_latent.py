"""5.4.5: standalone experimental LPH1 packets. Never interpreted as LPC1."""
from dataclasses import dataclass

import numpy as np

from . import vocoder as v
from .glottal import rosenberg
from .lpc_synthesis import Excitation, reconstruct
from .sources import _noise
from .voicing_onset import adaptive_support, starts, threshold

MAGIC = b"LPH1"


@dataclass(frozen=True)
class Latent:
    audible: v.Parameters
    phase_hz: np.ndarray


def encode(samples):
    """Apply the frozen C gate to original run starts, not to newly exposed ones."""
    p = v.unpack(v.encode(samples))
    signed = p.hz.copy()
    candidates = np.flatnonzero(starts(p.hz))
    if candidates.size:
        # C compares one hop to a delayed copy, up to 8000/80 + 1 samples.
        lookahead = v.FS // 80 + 1
        x = np.pad(np.asarray(samples, dtype=float),
                   (0, len(signed)*v.HOP - p.length + lookahead))
        for i in candidates:
            j = i*v.HOP
            lag = round(v.FS/p.hz[i])
            support = adaptive_support(x[j:j+v.HOP+lookahead], lag)
            following = p.rms[i+1] if i+1 < len(signed) else 0.
            if support < threshold(p.rms[i], following):
                signed[i] = -p.hz[i]
    rows = np.column_stack((p.reflections, signed, p.rms)).astype("<f8", copy=False)
    return v.HEADER.pack(MAGIC, p.length) + rows.tobytes()


def unpack(data):
    if not isinstance(data, bytes) or len(data) < v.HEADER.size:
        raise ValueError("Expected an LPH1 byte packet.")
    magic, length = v.HEADER.unpack_from(data)
    count = (length+v.HOP-1)//v.HOP
    if (magic != MAGIC or not 0 < length <= v.MAX_LENGTH
            or len(data) != v.HEADER.size + count*v.FIELDS*8):
        raise ValueError("Invalid LPH1 header or length.")
    rows = np.frombuffer(data, dtype="<f8", offset=v.HEADER.size).reshape(count, v.FIELDS)
    bank, signed, rms = rows[:, :v.ORDER], rows[:, v.ORDER], rows[:, -1]
    hz = np.abs(signed)
    if (not np.isfinite(rows).all() or np.any(np.abs(bank) >= 1)
            or np.any((rms < 0) | (rms > 16))
            or np.any((hz > 0) & ((hz < 80) | (hz > 500) | (rms == 0)))
            or np.any(np.signbit(signed) & ~starts(hz))):
        raise ValueError("Invalid LPH1 parameters or veto position.")
    return Latent(v.Parameters(length, bank, np.maximum(signed, 0.), rms), hz)


def _excite(packet, t):
    p = packet.audible
    centers = p.centers
    envelope = np.interp(t, centers, p.rms)
    noise = _noise(p.length, 540001)
    voiced = p.hz > 0
    if not voiced.any():
        return envelope * noise

    # Only the integral sees vetoed candidates. The divisor and mix follow C.
    hz = packet.phase_hz
    clock = np.interp(t, centers[hz > 0], hz[hz > 0])
    phase = np.zeros(p.length)
    phase[1:] = np.cumsum((clock[:-1]+clock[1:])/(2*v.FS))
    slope = np.diff(rosenberg(phase % 1), prepend=0.) * v.FS
    divisor = np.interp(t, centers[voiced], p.hz[voiced])
    pulse = slope / (divisor*np.pi*np.sqrt(15/16))
    mix = np.interp(t, centers, voiced.astype(float))
    return envelope*(np.sqrt(mix)*pulse + np.sqrt(1-mix)*noise)


def decode(data):
    """Decode only LPH1 bytes; peak protection is a separate post-process."""
    packet = unpack(data)
    p = packet.audible
    t = np.arange(p.length)
    with np.errstate(over="raise", invalid="raise"):
        excitation = _excite(packet, t)
        raw = reconstruct(Excitation(excitation, p.reflections, v.HOP, .97))
        gains = p.rms / np.maximum(v.levels(raw), 1e-8)
        output = raw*np.interp(t, p.centers, gains)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite LPH1 output.")
    return v.Synthesis(excitation, raw, output)
