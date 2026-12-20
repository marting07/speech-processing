"""Continuous inverse LPC and matched synthesis. No FFT or filter library."""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Excitation:
    residual: np.ndarray
    reflections: np.ndarray
    hop: int
    emphasis: float


@dataclass(frozen=True)
class Metrics:
    prediction_db: float | None
    reconstruction_db: float | None
    rms_error: float
    peak_error: float
    boundary_error: float
    max_reflection: float


def _samples(values):
    x = np.asarray(values)
    if (x.ndim != 1 or not x.size or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()):
        raise ValueError("Expected finite mono samples.")
    return x.astype(float, copy=False)


def _emphasize(x, alpha):
    out = x.copy()
    out[1:] -= alpha*x[:-1]
    return out


def _step(a, k):
    # Step up A(z) = 1 + a1 z^-1 + ...; a is in increasing lag order.
    return np.append(a + k*a[::-1], k)


def _estimate(frame, order):
    peak = np.max(np.abs(frame))
    if not peak:
        return np.zeros(order), np.zeros(order)
    x = frame/peak
    r = np.array([x[k:] @ x[:len(x)-k] for k in range(order+1)])
    r /= r[0]
    energy = 1.000001  # relative diagonal loading
    a = np.empty(0)
    reflection = np.empty(order)
    for i in range(order):
        k = -(r[i+1] + a @ r[i:0:-1])/energy
        if not abs(k) < 1:
            raise ValueError("Unstable LPC estimate.")
        reflection[i] = k
        a = _step(a, k)
        energy *= 1-k*k
    return reflection, a


def analyze(samples, fs, *, order=12, emphasis=.97):
    """Estimate on centered windows; invert on unwindowed, non-overlapping hops."""
    x = _samples(samples)
    if not isinstance(fs, (int, np.integer)) or not 8000 <= fs <= 48000:
        raise ValueError("Expected a sample rate of 8 to 48 kHz.")
    if not isinstance(order, int) or not 1 <= order <= 24 or not 0 <= emphasis < 1:
        raise ValueError("Use order 1 to 24 and pre-emphasis in [0, 1).")
    length, hop = round(.03*fs), round(.01*fs)
    window = .54 - .46*np.cos(2*np.pi*np.arange(length)/(length-1))
    u = _emphasize(x, emphasis)
    padded = np.pad(u, ((length-hop)//2, length))
    history = np.pad(u, (order, 0))
    residual = u.copy()
    bank = np.empty(((len(u)+hop-1)//hop, order))
    for j, start in enumerate(range(0, len(u), hop)):
        bank[j], a = _estimate(padded[start:start+length]*window, order)
        end = min(start+hop, len(u))
        for k, weight in enumerate(a, 1):
            residual[start:end] += weight*history[order+start-k:order+end-k]
    if not np.isfinite(residual).all():
        raise ValueError("Invalid residual.")
    return Excitation(residual, bank, hop, emphasis)


def quantize(packet):
    """Simulate signed 16-bit residual storage with a separate peak scale."""
    peak = np.max(np.abs(packet.residual))
    if not peak:
        return packet
    codes = np.rint(packet.residual/peak*32767).astype(np.int16)
    return replace(packet, residual=codes.astype(float)*(peak/32767))


def reconstruct(packet):
    """All-pole recursion from excitation alone. Both histories start at zero."""
    e = _samples(packet.residual)
    bank = np.asarray(packet.reflections)
    hop, alpha = packet.hop, packet.emphasis
    if (not isinstance(hop, int) or hop < 1 or not 0 <= alpha < 1
            or bank.ndim != 2 or bank.shape[0] != (len(e)+hop-1)//hop
            or not 1 <= bank.shape[1] <= 24 or bank.dtype.kind != "f"
            or not np.all(np.abs(bank) < 1)):
        raise ValueError("Invalid or unstable LPC parameters.")
    order = bank.shape[1]
    state = np.zeros(len(e)+order)
    with np.errstate(over="raise", invalid="raise"):
        for j, row in enumerate(bank):
            a = np.empty(0)
            for k in row:
                a = _step(a, k)
            reverse = a[::-1].copy()
            for n in range(j*hop, min((j+1)*hop, len(e))):
                state[n+order] = e[n] - reverse @ state[n:n+order]
        y = state[order:]
        for n in range(1, len(y)):
            y[n] += alpha*y[n-1]
    if not np.isfinite(y).all():
        raise ValueError("Non-finite LPC reconstruction.")
    return y


def _ratio(x, error):
    power, noise = x @ x, error @ error
    if not power:
        return None
    return float(10*(np.log10(power)-np.log10(noise))) if noise else float("inf")


def measure(original, packet, reconstructed):
    x, y = _samples(original), _samples(reconstructed)
    if x.shape != y.shape or y.shape != packet.residual.shape:
        raise ValueError("Mismatched sample counts.")
    diff = y-x
    jumps = np.diff(diff)[packet.hop-1::packet.hop]
    return Metrics(_ratio(_emphasize(x, packet.emphasis), packet.residual),
                   _ratio(x, diff), float(np.sqrt(np.mean(diff**2))),
                   float(np.max(np.abs(diff))), float(np.max(np.abs(jumps), initial=0.)),
                   float(np.max(np.abs(packet.reflections))))
