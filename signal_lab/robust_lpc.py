"""4.9: mixture-only experimental LPC estimators and frozen tracking paths."""
from dataclasses import dataclass

import numpy as np

from .consensus_variants import alternatives
from .formant_costs import components
from .formant_tracking import best_path
from .formant_tradeoffs import trace
from .formants import durand_kerner
from .multiorder import pool
from .pole_models import FS, ORDERS, burg, information_scores, prepare
from .robust_formants import candidates
from .transforms import fft, ifft

BANKS = ("Burg", "LPC-A", "LPC-B", "LPC-C", "LPC-D")
SELECTORS = ("4.5", "D")
NFFT = 512
MAX_ORDER = max(ORDERS)


def noise_profile(frames):
    """Offline order statistic per FFT bin. The padded grid also avoids lag wrap."""
    n, width = frames.shape
    if not n or width+MAX_ORDER > NFFT or not np.isfinite(frames).all():
        raise ValueError("Expected finite frames with room for linear lags")
    spectrum = fft(np.pad(frames, ((0, 0), (0, NFFT-width))))
    powers = abs(spectrum)**2
    floor = np.sort(powers, axis=0)[(n-1)//5]/(-np.log(.8))
    mirror = (-np.arange(NFFT)) % NFFT
    return spectrum, .5*(floor+floor[mirror])


def lattice(frames, fraction=None):
    """A: adaptive residual weights. D: adaptive quadratic loading."""
    f = b = frames
    a = np.ones((len(frames), 1))
    result = {}
    for order in range(1, MAX_ORDER+1):
        u, v = f[:, 1:], b[:, :-1]
        energy = u*u+v*v
        if fraction is None:
            size = np.sqrt(energy)
            cutoff = 1.5*np.maximum(np.median(size, axis=1, keepdims=True), 1e-15)
            weight = np.minimum(1., cutoff/np.maximum(size, 1e-15))
            cross = (weight*u*v).sum(axis=1)
            total = (weight*energy).sum(axis=1)
        else:
            cross = (u*v).sum(axis=1)
            total = energy.sum(axis=1)*(1+.10*(order/MAX_ORDER)*fraction)
        k = np.clip(-2*cross/np.maximum(total, 1e-30), -.999999, .999999)
        a = np.column_stack((a, np.zeros(len(a))))
        a += k[:, None]*a[:, ::-1]
        f, b = u+k[:, None]*v, v+k[:, None]*u
        if order in ORDERS:
            result[order] = a
    return result


def corrected_lpc(lags, noise_lags):
    """B: retry an entire polynomial family, never mix corrections across orders."""
    original = lags[:, 0]
    if np.any(original <= 0) or not np.isfinite(lags).all() or not np.isfinite(noise_lags).all():
        raise ValueError("Expected finite autocorrelations with positive signal energy")
    result = {p: np.empty((len(lags), p+1)) for p in ORDERS}
    used = np.zeros(len(lags))
    pending = np.arange(len(lags))
    for strength in [*(.8/2**i for i in range(9)), 0.]:
        if not len(pending):
            break
        r = lags[pending]-strength*noise_lags
        r[:, 0] += 1e-8*original[pending]
        error = r[:, 0].copy()
        floor = 1e-10*original[pending]
        valid = error > floor
        a = np.ones((len(r), 1))
        for p in range(1, MAX_ORDER+1):
            k = -(a*r[:, p:0:-1]).sum(axis=1)/np.where(valid, error, 1.)
            valid &= abs(k) < .999999
            k[~valid] = 0.
            a = np.column_stack((a, np.zeros(len(a))))
            a += k[:, None]*a[:, ::-1]
            error *= 1-k*k
            valid &= error > floor
            if p in ORDERS:
                result[p][pending] = a
        used[pending[valid]] = strength
        pending = pending[~valid]
    if len(pending):
        raise ArithmeticError("Invalid reflection even without noise subtraction")
    return result, used


def subtract(spectrum, floor, width):
    """C: preserve the phase and crop the reconstructed analysis window."""
    power = abs(spectrum)**2
    retained = np.maximum(power-floor, .05*power)
    gain = np.sqrt(np.divide(retained, power, out=np.zeros_like(power), where=power > 0))
    return ifft(spectrum*gain).real[:, :width]


def estimators(panel):
    spectrum, floor = noise_profile(panel.frames)
    x = panel.frames[panel.periodic]
    spec = spectrum[panel.periodic]
    power = abs(spec)**2
    lags = ifft(power).real[:, :MAX_ORDER+1]
    noise_lags = ifft(floor).real[:MAX_ORDER+1]
    corrected, strength = corrected_lpc(lags, noise_lags)
    fraction = np.minimum(1., noise_lags[0]/lags[:, 0])
    conditioned = subtract(spec, floor, x.shape[1])
    return {"Burg": dict(burg(x)), "LPC-A": lattice(x), "LPC-B": corrected,
            "LPC-C": dict(burg(conditioned)), "LPC-D": lattice(x, fraction)}, strength


@dataclass(frozen=True)
class Result:
    pools: list
    paths: dict
    unresolved: int


def track_bank(panel, coeff):
    active = np.flatnonzero(panel.periodic)
    pools = [None]*len(panel.times)
    changed = pools.copy()
    unresolved = 0
    if len(active):
        roots = {p: durand_kerner(coeff[p]) for p in ORDERS}
        unresolved = sum(int((~np.isfinite(z).all(axis=1)).sum()) for z in roots.values())
        # Score all predictors on the same observed window, including LPC-C.
        scores = information_scores(panel.frames[active], coeff)["MDL"]
        for j, i in enumerate(active):
            mag = panel.magnitude[i]
            poles = [(f, b, p) for p in ORDERS for f, b in candidates(roots[p][j], mag)]
            frame = pool(poles, mag, scores[j])
            if frame is not None:
                pools[i] = frame
                terms = components(frame, mag, scores[j])
                changed[i] = alternatives(frame, terms, mag)["D"]
    paths = {name: trace(frames, best_path(frames))
             for name, frames in zip(SELECTORS, (pools, changed), strict=True)}
    return Result(pools, paths, unresolved)


def infer(audio):
    """Full mixture only. Neither ground truth nor trial metadata enters here."""
    panel = prepare(audio, FS)
    if not len(panel.times):
        raise ValueError("Expected at least one analysis frame")
    if not panel.periodic.any():
        return panel.times, {k: track_bank(panel, {}) for k in BANKS}, np.empty(0)
    models, strength = estimators(panel)
    return panel.times, {k: track_bank(panel, models[k]) for k in BANKS}, strength
