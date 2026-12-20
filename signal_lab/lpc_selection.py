"""Experimental order selection from observed audio only. No synthesis metadata."""
from dataclasses import dataclass

import numpy as np

from .pole_models import ORDERS, burg, fit_bank, information_scores, prepare
from .robust_formants import Result, adaptive_filter, associate, candidates, evaluate, observations
from .transforms import fft
from .vocal_tract import FS

SELECTORS = ("Spectral", "Geometry", "Hybrid")
METHODS = ("MDL", 8, 10, *SELECTORS)
CONTROLS = ("Feasible MDL", "Hybrid local")


def spectral_weights(frames, n):
    """Compare local power to a wider neighborhood on the residual frequency grid."""
    grid = np.arange(n//2+1)*FS/n
    original = np.arange(frames.shape[1]//2+1)*FS/frames.shape[1]
    power = abs(fft(frames)[:, :len(original)])**2
    distance = abs(original[:, None]-grid)

    def smooth(width):
        mask = distance <= width
        return power @ (mask/mask.sum(0))

    # Do not interpret floating-point leakage in empty bands as resonance.
    floor = np.maximum(power.max(1, keepdims=True)*1e-12, 1e-30)
    contrast = smooth(100)/np.maximum(smooth(500), floor)
    return 1 + .75*np.clip(contrast-1, 0, 2)


def spectral_scores(frames, coeff, weights):
    """Weighted residual MDL with identical weights and sample support for all p."""
    n = frames.shape[1]-max(ORDERS)
    one_sided = weights.copy()
    one_sided[:, 1:(n+1)//2] *= 2
    one_sided /= one_sided.sum(1, keepdims=True)
    scores = []
    for p in ORDERS:
        e = frames[:, -n:].copy()
        for j in range(1,p+1):
            e += coeff[p][:, j:j+1]*frames[:, -n-j:-j]
        power = abs(fft(e)[:, :weights.shape[1]])**2/n
        energy = (power*one_sided).sum(1)
        scores.append(n*np.log(np.maximum(energy, 1e-30))+p*np.log(n))
    return np.stack(scores, axis=1)


def geometry_costs(freq, width, roots):
    """Match individual poles to adjacent orders, even without a full triplet."""
    valid = np.isfinite(freq).all(2)
    costs = np.zeros(valid.shape)
    for k, p in enumerate(ORDERS):
        if p not in roots:
            continue
        z = roots[p]
        radius = abs(z)
        hz = FS*np.angle(z)/(2*np.pi)
        bw = -FS*np.log(np.maximum(radius,1e-30))/np.pi
        stable = (z.imag>1e-7) & (radius<1)
        for j in (k-1,k+1):
            if not 0 <= j < len(ORDERS):
                continue
            distance = (abs(freq[:,j,:,None]-hz[:,None,:])/150
                        + abs(width[:,j,:,None]-bw[:,None,:])/600)
            nearest = np.where(stable[:,None,:],distance,2.).min(axis=2)
            costs[:,j] += np.minimum(nearest,2).sum(1)
    costs[:,1:-1] /= 2
    costs += width.sum(2)/1200 + .5*np.arange(len(ORDERS))
    return np.where(valid, costs, np.inf)


def hybrid_orders(costs, freq, orders=ORDERS):
    """Causal switching cost. A gap clears both the previous order and triplet."""
    selected = np.zeros(len(costs), int)
    previous = None
    for i, row in enumerate(costs):
        if not np.isfinite(row).any():
            previous = None
            continue
        if previous is not None:
            jump = np.minimum(abs(freq[i]-previous)/150, 2).sum(1)
            row = row + np.where(np.isfinite(jump), jump, np.inf)
            row = row + .5*(np.array(orders) != selected[i-1])
        j = row.argmin()
        selected[i] = orders[j]
        previous = freq[i,j]
    return selected


@dataclass(frozen=True)
class Selection:
    orders: dict
    spectral: np.ndarray
    geometry: np.ndarray


def select(panel, bank):
    """Score all four Burg orders. Zero means abstention, not a fitted order."""
    n = len(panel.times)
    idx = np.flatnonzero(panel.periodic)
    shape = (n,len(ORDERS))
    mdl = np.full(shape, np.inf)
    spectral = np.full(shape, np.inf)
    freq = np.full((*shape,3), np.nan)
    width = np.full_like(freq, np.nan)
    if len(idx):
        frames = panel.frames[idx]
        coeff = dict(burg(frames))
        mdl[idx] = information_scores(frames,coeff)["MDL"]
        weights = spectral_weights(frames,frames.shape[1]-max(ORDERS))
        spectral[idx] = spectral_scores(frames,coeff,weights)
        for j,p in enumerate(ORDERS):
            for i in idx:
                poles = candidates(bank.roots[p][i],panel.magnitude[i])
                triplet = associate(poles)
                if triplet is not None:
                    freq[i,j], width[i,j] = triplet
    geometry = geometry_costs(freq,width,bank.roots)
    possible = np.isfinite(geometry)
    usable = possible.any(1)
    spectral[~possible] = np.inf
    choices = {}
    gated = np.where(possible, mdl, np.inf)
    for name, costs in (("Spectral",spectral), ("Geometry",geometry), ("Feasible MDL",gated)):
        choices[name] = np.where(usable, np.array(ORDERS)[costs.argmin(1)], 0)
    combined = .8*mdl + .2*spectral
    # Put residual scores on the same scale as the causal motion penalty.
    relative = combined[usable]
    combined[usable] = (relative-relative.min(1,keepdims=True))/5
    combined += .25*geometry
    choices["Hybrid"] = hybrid_orders(combined,freq)
    choices["Hybrid local"] = np.where(usable, np.array(ORDERS)[combined.argmin(1)], 0)
    return Selection(choices,spectral,geometry)


def track(panel, bank, orders):
    roots = [bank.roots[p][i] if p else np.empty(0,complex) for i,p in enumerate(orders)]
    f,b = observations(panel,roots,True)
    states,r = adaptive_filter(f,b,panel.dt)
    return Result(panel.times,f,b,states,orders,r)


def compare(samples, fs, frame_ms=30, hop_ms=10, *, methods=METHODS):
    if not methods or any(name not in METHODS+CONTROLS for name in methods):
        raise ValueError("Unknown LPC comparison method.")
    panel = prepare(samples,fs,frame_ms,hop_ms)
    bank = fit_bank(panel,"Burg")
    selected = select(panel,bank)
    return {name: (track(panel,bank,selected.orders[name]) if name in selected.orders
                   else evaluate(panel,bank,name)) for name in methods}
