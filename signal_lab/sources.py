"""Reproducible signals and integer PCM RIFF input/output, no audio codecs."""
from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np

KINDS = ("Sine", "Two tones", "Chirp", "Harmonics", "Square", "Triangle",
         "Sawtooth", "White noise", "Impulse", "Step", "Silence")
MAX_SECONDS = 30
MAX_BYTES = 12_000_000


@dataclass(frozen=True)
class Audio:
    samples: np.ndarray
    fs: int
    description: str


def _noise(n, seed):
    """Park-Miller uniform sequence and Box-Muller transform."""
    if not isinstance(seed, int) or not 1 <= seed < 2147483647:
        raise ValueError("Seed must be between 1 and 2147483646.")
    u = np.empty(2*((n+1)//2))
    for i in range(len(u)):
        seed = (16807*seed) % 2147483647
        u[i] = seed / 2147483647
    radius = np.sqrt(-2*np.log(u[::2]))
    angle = 2*np.pi*u[1::2]
    return np.column_stack((radius*np.cos(angle), radius*np.sin(angle))).ravel()[:n]


def generate(kind="Sine", fs=8000, seconds=1., frequency=440., second=1200.,
             amplitude=.6, phase=0., seed=13, snr_db=None):
    if not isinstance(fs, int) or not 8000 <= fs <= 48000:
        raise ValueError("Select an integer rate from 8 to 48 kHz.")
    if kind not in KINDS or not .01 <= seconds <= MAX_SECONDS or not 0 < amplitude <= 1:
        raise ValueError("Check waveform, duration and peak level.")
    if not np.isfinite(phase):
        raise ValueError("Invalid phase.")
    n = round(seconds*fs)
    t = np.arange(n)/fs
    if kind == "Silence":
        x = np.zeros(n)
    elif kind == "White noise":
        x = _noise(n, seed)
    elif kind in ("Impulse", "Step"):
        x = np.zeros(n)
        x[n//2:] = 1 if kind == "Step" else 0
        x[n//2] = 1
    else:
        if not 0 < frequency < fs/2:
            raise ValueError("Frequency must be positive and below Nyquist.")
        if kind in ("Two tones", "Chirp") and not 0 < second < fs/2:
            raise ValueError("Second frequency must be positive and below Nyquist.")
        cycles = frequency*t + phase/360
        if kind == "Chirp":
            cycles += .5*(second-frequency)*t*t/t[-1]
        x = np.sin(2*np.pi*cycles)
        if kind == "Two tones":
            x += np.sin(2*np.pi*second*t)
        elif kind == "Harmonics":
            for k in range(2, 7):
                if k*frequency < fs/2:
                    x += np.sin(2*np.pi*k*cycles)/k
        elif kind == "Square":
            x = np.where(cycles % 1 < .5, 1., -1.)
        elif kind == "Triangle":
            x = 1 - 4*np.abs((cycles+.25) % 1 - .5)
        elif kind == "Sawtooth":
            x = 2*(cycles % 1) - 1
    if snr_db is not None:
        if kind in ("Silence", "White noise") or not -20 <= snr_db <= 80:
            raise ValueError("SNR requires a reference signal and -20 to 80 dB.")
        noise = _noise(n, seed)
        noise -= noise.mean()
        x += noise * np.sqrt((x @ x)/(noise @ noise)) * 10**(-snr_db/20)
    # One gain for the whole mix preserves SNR and prevents clipping.
    if kind != "Silence":
        peak = np.max(np.abs(x))
        if not np.isfinite(peak) or peak < 1e-12:
            raise ValueError("Degenerate waveform.")
        x *= amplitude / peak
    x.flags.writeable = False
    return Audio(x, fs, kind)


def _decode(data, bits):
    if bits == 8:
        return (np.frombuffer(data, 'u1').astype(float)-128)/128
    if bits == 24:
        b = np.frombuffer(data, 'u1').reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        return ((v ^ 0x800000) - 0x800000)/8388608
    return np.frombuffer(data, '<i' + str(bits//8)).astype(float) / 2**(bits-1)


def load_wav(path):
    """Skip ancillary chunks, including their alignment byte; reject ambiguous PCM."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Choose a regular WAV file of at most 12 MB.")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES+1)
    if not 12 <= len(raw) <= MAX_BYTES or raw[:4] != b'RIFF' or raw[8:12] != b'WAVE':
        raise ValueError("Expected a little-endian RIFF/WAVE file.")
    if struct.unpack_from('<I', raw, 4)[0] != len(raw)-8:
        raise ValueError("Incorrect RIFF length.")
    pos = 12
    chunks = {}
    while pos < len(raw):
        if pos+8 > len(raw):
            raise ValueError("Truncated chunk header.")
        key, size = struct.unpack_from('<4sI', raw, pos)
        pos += 8
        end = pos+size
        if end > len(raw):
            raise ValueError("Truncated WAV chunk.")
        if key in (b'fmt ', b'data'):
            if key in chunks:
                raise ValueError("Duplicate WAV chunk.")
            chunks[key] = memoryview(raw)[pos:end]
        pos = end + size % 2
    fmt = chunks.get(b'fmt ', b'')
    data = chunks.get(b'data', b'')
    if len(fmt) < 16 or not data:
        raise ValueError("Missing PCM format or samples.")
    codec, channels, fs, rate, align, bits = struct.unpack_from('<HHIIHH', fmt)
    if codec != 1 or bits not in (8, 16, 24, 32) or channels not in (1, 2):
        raise ValueError("Only mono/stereo integer PCM (8, 16, 24 or 32 bit) is supported.")
    if not 8000 <= fs <= 48000 or align != channels*bits//8 or rate != fs*align:
        raise ValueError("Expected consistent PCM at 8 to 48 kHz.")
    if len(data) % align or len(data) > MAX_SECONDS*fs*align:
        raise ValueError("Incomplete frame or duration over 30 seconds.")
    x = _decode(data, bits)
    if channels == 2:
        x = x.reshape(-1, 2).mean(axis=1)
    x.flags.writeable = False
    return Audio(x, fs, f"WAV PCM{bits} / " + ("mono" if channels == 1 else "stereo averaged"))


def save_wav(path, audio):
    """Write a new mono PCM16 file. Never overwrite an existing recording."""
    x, fs = audio.samples, audio.fs
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or np.max(np.abs(x)) > 1:
        raise ValueError("Expected finite mono samples within [-1, 1].")
    data = np.clip(np.rint(x*32768), -32768, 32767).astype('<i2').tobytes()
    header = struct.pack('<4sI4s4sIHHIIHH4sI', b'RIFF', 36+len(data), b'WAVE',
                         b'fmt ', 16, 1, 1, fs, 2*fs, 2, 16, b'data', len(data))
    with Path(path).open('xb') as f:
        f.write(header)
        f.write(data)
