"""Experimental prediction models for stage 4.1. All arrays are frame-major."""
from dataclasses import dataclass

import numpy as np

from .formants import analysis_audio, durand_kerner
from .pitch import _curves
from .transforms import fft, window
from .vocal_tract import FS

ORDERS = (6, 8, 10, 12)
MODELS = ("Levinson", "Burg", "Weighted")
RULES = (*ORDERS, "AIC", "MDL")


@dataclass(frozen=True)
class Panel:
    times: np.ndarray
    frames: np.ndarray
    periodic: np.ndarray
    magnitude: np.ndarray
    dt: float


def prepare(samples, fs, frame_ms=30, hop_ms=10):
    if not 20 <= frame_ms <= 40 or not 5 <= hop_ms <= 15:
        raise ValueError("Invalid frame or hop.")
    x = analysis_audio(samples, fs)
    n, hop = round(FS*frame_ms/1000), round(FS*hop_ms/1000)
    starts = np.arange(0, len(x)-n+1, hop)
    indices = starts[:, None]+np.arange(n)
    raw = x[indices]
    raw -= raw.mean(axis=1, keepdims=True)
    periodic = raw.std(axis=1) > 1e-5
    if periodic.any():
        ac, _ = _curves(raw[periodic], min(n//2, 100))
        periodic[periodic] = ac[:, 16:].max(1) >= .35
    x[1:] -= .97*x[:-1]
    frames = x[indices]
    frames -= frames.mean(axis=1, keepdims=True)
    frames *= window("Hamming", n)
    mag = np.abs(fft(frames)[:, :n//2+1]) if len(starts) else np.empty((0,n//2+1))
    return Panel((starts+(n-1)/2)/FS, frames, periodic, mag, hop/FS)


def _extend(a, k):
    out = np.zeros((len(a), a.shape[1]+1))
    out[:, :-1] = a
    out[:, 1:] += k[:, None]*a[:, ::-1]
    return out


def levinson(frames):
    """All nested orders, using the same ridge as stage 4."""
    r = np.stack([(frames[:, :frames.shape[1]-j]*frames[:, j:]).sum(1)
                  for j in range(max(ORDERS)+1)], axis=1)
    a = np.ones((len(frames), 1))
    e = r[:, 0]*(1+1e-8)
    for p in range(1, max(ORDERS)+1):
        k = -(a*r[:, p:0:-1]).sum(1)/np.maximum(e, 1e-30)
        a = _extend(a, k)
        e *= 1-k*k
        if p in ORDERS:
            yield p, a


def burg(frames, weighted=False):
    """Lattice recursion using simultaneous forward and backward prediction errors."""
    f = b = frames
    a = np.ones((len(frames), 1))
    for p in range(1, max(ORDERS)+1):
        forward, backward = f[:, 1:], b[:, :-1]
        energy = forward**2 + backward**2
        if weighted:
            # Limit the leverage of large prediction errors (e.g. glottal pulses).
            scale = energy.mean(axis=1, keepdims=True)
            weight = .75 + .25/(1+energy/np.maximum(2*scale, 1e-30))
            cross = (weight*forward*backward).sum(1)
            total = (weight*energy).sum(1)
        else:
            cross = (forward*backward).sum(1)
            total = energy.sum(1)
        k = np.clip(-2*cross/np.maximum(total, 1e-30), -.999999, .999999)
        a = _extend(a, k)
        f = forward+k[:, None]*backward
        b = backward+k[:, None]*forward
        if p in ORDERS:
            yield p, a


def information_scores(frames, coefficients):
    """Compare ordinary forward errors on exactly the same samples for every p."""
    n = frames.shape[1]-max(ORDERS)
    scores = []
    for p in ORDERS:
        a = coefficients[p]
        residual = frames[:, -n:].copy()
        for j in range(1, p+1):
            residual += a[:, j:j+1]*frames[:, -n-j:-j]
        scores.append(n*np.log(np.maximum((residual**2).mean(1), 1e-30)))
    likelihood = np.stack(scores, axis=1)
    return {"AIC": likelihood+2*np.array(ORDERS),
            "MDL": likelihood+np.log(n)*np.array(ORDERS)}


@dataclass(frozen=True)
class ModelBank:
    orders: dict
    roots: dict

    def select(self, rule):
        if rule not in RULES:
            raise ValueError("Unknown order selection rule.")
        selected = self.orders[rule]
        return selected, [self.roots[p][i] if p else np.empty(0,complex)
                          for i,p in enumerate(selected)]


def fit_bank(panel, model):
    if model not in MODELS:
        raise ValueError("Unknown prediction model.")
    idx = np.flatnonzero(panel.periodic)
    frames = panel.frames[idx]
    orders = {rule: np.zeros(len(panel.times), int) for rule in RULES}
    roots = {}
    if len(idx):
        coeff = dict(levinson(frames) if model == "Levinson" else burg(frames, model == "Weighted"))
        for rule, scores in information_scores(frames, coeff).items():
            orders[rule][idx] = np.array(ORDERS)[scores.argmin(1)]
        for p in ORDERS:
            orders[p][idx] = p
            roots[p] = np.full((len(panel.times),p), complex(np.nan,np.nan))
            roots[p][idx] = durand_kerner(coeff[p])
    return ModelBank(orders,roots)
