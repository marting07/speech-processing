"""5.3: controlled excitation replacement, independent of the pitch estimator."""
from dataclasses import dataclass, replace

import numpy as np

from .lpc_synthesis import analyze, reconstruct
from .sources import _noise

SYNTHETIC = ("Impulses", "Rosenberg", "Mixed")
REFERENCE = "Residual"


@dataclass(frozen=True)
class Render:
    excitation: np.ndarray
    output: np.ndarray


def rosenberg(phase):
    """Unit flow in one cycle, followed by a closed interval."""
    phase = np.asarray(phase, dtype=float)
    if not np.all((0 <= phase) & (phase <= 1)):
        raise ValueError("Expected phases in [0, 1].")
    return np.where(phase < .4, .5*(1-np.cos(np.pi*phase/.4)),
                    np.where(phase < .6, np.cos(.5*np.pi*(phase-.4)/.2), 0.))


def impulses(cycles):
    """Place a unit pulse at phase zero and each subsequent cycle crossing."""
    x = np.zeros(len(cycles))
    x[0] = 1.
    whole = np.floor(cycles)
    for i in np.flatnonzero(np.diff(whole)):
        fraction = (whole[i+1]-cycles[i])/(cycles[i+1]-cycles[i])
        x[i] += 1-fraction
        x[i+1] += fraction
    return x


def _unit(x):
    energy = x @ x
    if not 0 < energy < np.inf:
        raise ValueError("Degenerate excitation.")
    return x/np.sqrt(energy)


def sources(n, fs, f0, end=None, *, noise=.2, seed=530001):
    """Unit-energy sources for a linear F0 contour (Hz), with no hop resets."""
    end = f0 if end is None else end
    if (not isinstance(fs, (int, np.integer)) or not 8000 <= fs <= 48000
            or not isinstance(n, (int, np.integer)) or n < round(.04*fs)
            or not 70 <= f0 <= 400 or not 70 <= end <= 400 or not 0 <= noise <= 1):
        raise ValueError("Use at least 40 ms, 8-48 kHz, 70-400 Hz and noise fraction 0-1.")
    t = np.arange(n)/fs
    cycles = f0*t + .5*(end-f0)*t*t/(n/fs)
    train = impulses(cycles)
    train = _unit(train-train.mean())
    flow = rosenberg(cycles % 1)
    pulse = np.diff(flow, prepend=0.)
    pulse = _unit(pulse-pulse.mean())
    # Orthogonalize so power fractions are exact before envelope modulation.
    z = _noise(n, seed)
    z -= z.mean()
    z = _unit(z - (z @ pulse)*pulse)
    mixed = np.sqrt(1-noise)*pulse + np.sqrt(noise)*z
    return dict(zip(SYNTHETIC, (train, pulse, mixed), strict=True))


def _envelope(residual, hop):
    starts = np.arange(0, len(residual), hop)
    lengths = np.minimum(hop, len(residual)-starts)
    levels = np.sqrt(np.add.reduceat(residual**2, starts)/lengths)
    centers = starts + (lengths-1)/2
    return np.interp(np.arange(len(residual)), centers, levels)


def render(packet, fs, f0, end=None, *, start=0, noise=.2, seed=530001):
    """Keep the LPC bank, prefix and synthesis history identical across sources."""
    e = packet.residual
    if not isinstance(start, int) or not 0 <= start < len(e):
        raise ValueError("Invalid replacement start.")
    target = e[start:]
    raw = sources(len(target), fs, f0, end, noise=noise, seed=seed)
    outputs = {REFERENCE: Render(e, reconstruct(packet))}
    envelope = _envelope(target, packet.hop)
    gain = np.sqrt(target @ target)
    for name, source in raw.items():
        new = e.copy()
        if gain:
            new[start:] = gain*_unit(source*envelope)
        outputs[name] = Render(new, reconstruct(replace(packet, residual=new)))
    return outputs


def compare(samples, fs, f0, *, noise=.2):
    """One analysis per comparison, always using the frozen 5.2 defaults."""
    return render(analyze(samples, fs), fs, f0, noise=noise)
