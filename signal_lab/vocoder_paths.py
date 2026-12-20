"""5.4.4: diagnostic decoder paths, never called by the production vocoder."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from . import vocoder as v
from .glottal import rosenberg
from .lpc_synthesis import Excitation, reconstruct
from .sources import _noise

FACTORS = tuple("".join(bits) for bits in product("01", repeat=3))
METHODS = (*FACTORS, "restore_lpc", "restore_de", "restore_both", "gain54")


@dataclass(frozen=True)
class Path:
    raw: np.ndarray
    gain: np.ndarray
    output: np.ndarray


def restore_points(a, b):
    vetoes = np.flatnonzero(a.hz != b.hz)
    following = vetoes[vetoes+1 < len(a.hz)]+1
    return np.floor(a.centers[following]).astype(int)+1


def factors(p, t, fallback=None):
    mask = p.hz > 0
    balance = np.interp(t, p.centers, mask.astype(float))
    if mask.any():
        freq = np.interp(t, p.centers[mask], p.hz[mask])
    else:
        freq = fallback if fallback is not None else np.full(p.length, 100.)
    phase = np.zeros(p.length)
    phase[1:] = np.cumsum((freq[:-1]+freq[1:])/(2*v.FS))
    slope = np.diff(rosenberg(phase % 1), prepend=0.)*v.FS
    return slope, freq, balance


def coefficients(bank):
    result = []
    for row in bank:
        a = np.empty(0)
        for k in row:
            a = np.append(a+k*a[::-1], k)
        result.append(a[::-1].copy())
    return result


def filter_path(e, coeffs, points=(), lpc_ref=None, de_ref=None):
    """Replace internal state before the sample, never rewrite emitted values."""
    order = len(coeffs[0])
    state = np.zeros(len(e)+order)
    raw = np.empty_like(e)
    memory = 0.
    resets = set(points)
    for n in range(len(e)):
        if n in resets:
            if lpc_ref is not None:
                state[n:n+order] = lpc_ref[n-order:n]
            if de_ref is not None:
                memory = de_ref[n-1]
        value = e[n] - coeffs[n//v.HOP] @ state[n:n+order]
        state[n+order] = value
        memory = value + .97*memory
        raw[n] = memory
    return raw


def normalize(p, raw, gain=None):
    if gain is None:
        ratios = p.rms/np.maximum(v.levels(raw), 1e-8)
        gain = np.interp(np.arange(p.length), p.centers, ratios)
    output = raw*gain
    if not np.isfinite(output).all():
        raise ArithmeticError("Invalid hybrid output")
    return Path(raw, gain, output)


def paths(original, candidate):
    a, b = v.unpack(original), v.unpack(candidate)
    if (a.length != b.length or not np.array_equal(a.reflections, b.reflections)
            or not np.array_equal(a.rms, b.rms) or np.any((a.hz != b.hz) & (b.hz != 0))):
        raise ValueError("Expected matched LPC1 packets differing only by vetoes")
    t = np.arange(a.length)
    env = np.interp(t, a.centers, a.rms)
    noise = _noise(a.length, 540001)
    base = factors(a, t)
    parts = (base, factors(b, t, base[1]))
    coeffs = coefficients(a.reflections)
    ref = v.decode(original)
    trial = v.decode(candidate)
    result = {}
    for key in FACTORS:
        if original == candidate and key not in ("000", "111"):
            result[key] = result["000"]
            continue
        i, j, k = map(int, key)
        pulse = parts[i][0]/(parts[j][1]*np.pi*np.sqrt(15/16))
        mix = parts[k][2]
        e = env*(np.sqrt(mix)*pulse+np.sqrt(1-mix)*noise)
        raw = filter_path(e, coeffs)
        path = normalize(a, raw)
        if key in ("000", "111"):
            truth = ref if key == "000" else trial
            if not (np.array_equal(e, truth.excitation) and np.array_equal(raw, truth.raw)
                    and np.array_equal(path.output, truth.output)):
                raise ArithmeticError("Decoder replay mismatch")
        result[key] = path

    points = restore_points(a, b)
    if len(points):
        # 5.2 without de-emphasis returns the exact all-pole state history.
        lpc = reconstruct(Excitation(ref.excitation, a.reflections, v.HOP, 0.))
        for key, history, prev in (("restore_lpc", lpc, None), ("restore_de", None, ref.raw),
                                   ("restore_both", lpc, ref.raw)):
            result[key] = normalize(a, filter_path(trial.excitation, coeffs, points, history, prev))
    else:
        for key in ("restore_lpc", "restore_de", "restore_both"):
            result[key] = result["111"]
    result["gain54"] = normalize(a, trial.raw, result["000"].gain)
    return result
