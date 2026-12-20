"""Causal pole association and adaptive uncertainty for the experimental lab."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .formants import resonances, smooth
from .pole_models import fit_bank, prepare
from .vocal_tract import FS


def candidates(roots, spectrum):
    """Keep all supported stable poles before choosing a triplet."""
    z = roots[(roots.imag > 1e-7) & (np.abs(roots) < 1)]
    f = FS*np.angle(z)/(2*np.pi)
    b = -FS*np.log(np.abs(z))/np.pi
    good = (f >= 100) & (f <= 3750) & (b >= 10) & (b <= 600)
    grid = np.arange(len(spectrum))*FS/(2*(len(spectrum)-1))
    floor = spectrum.max()*10**(-45/20)
    return [(f[i],b[i]) for i in np.argsort(f) if good[i] and
            spectrum[np.abs(grid-f[i])<=180].max() >= floor]


def associate(poles, previous=None):
    """Enumerate ordered triplets. No targets, look-ahead or duplicated poles."""
    best, cost = None, np.inf
    for triplet in combinations(poles,3):
        f, b = np.array(triplet).T
        if np.min(np.diff(f)) < 100:
            continue
        # Soft search bands discourage assigning high-frequency noise poles to F1.
        outside = np.maximum(0, [150,500,1700]-f) + np.maximum(0, f-[1050,2800,3500])
        score = b.sum()/300 + outside.sum()/150
        if previous is not None:
            score += np.minimum(abs(f-previous)/150, 3.).sum()
        if score < cost:
            cost, best = score, (f,b)
    return best


def observations(panel, roots, temporal, *, bands_only=False):
    """Matched controls: rank by bandwidth alone, or use previous observations."""
    freq = np.full((len(roots),3),np.nan)
    width = np.full_like(freq,np.nan)
    grid = np.arange(panel.magnitude.shape[1])*FS/panel.frames.shape[1]
    previous = None
    for i, z in enumerate(roots):
        if not len(z):
            previous = None
            continue
        spectrum = panel.magnitude[i]
        if temporal or bands_only:
            choice = associate(candidates(z,spectrum),previous if temporal else None)
            if choice is None:
                previous = None
                continue
            freq[i],width[i] = choice
            previous = freq[i]
        else:
            f,b = resonances(z)
            if (np.isfinite(f).all() and
                    all(spectrum[abs(grid-value)<=180].max() >= spectrum.max()*10**(-45/20)
                        for value in f)):
                freq[i],width[i] = f,b
    return freq,width


def adaptive_filter(measured, bandwidth, dt):
    """Six states. The diagonal of R varies with pole width and recent instability."""
    if measured.shape != bandwidth.shape or measured.shape[1:] != (3,) or not 0 < dt < 1:
        raise ValueError("Expected aligned formant triplets and a positive time step.")
    states = np.full((len(measured),6),np.nan)
    variance = np.full_like(measured,np.nan,dtype=float)
    transition = np.eye(6)
    transition[:3,3:] = dt*np.eye(3)
    g = np.vstack((.5*dt*dt*np.eye(3),dt*np.eye(3)))
    process = 4e9*(g @ g.T)
    state = None
    instability = np.zeros(3)
    for i,(obs,bw) in enumerate(zip(measured,bandwidth,strict=True)):
        if not np.isfinite(obs).all() or not np.isfinite(bw).all() or np.any(bw <= 0):
            state = None
            continue
        if state is not None:
            predicted = transition @ state
            innovation = obs-predicted[:3]
            if np.max(abs(innovation)) > 350:
                state = None
        if state is None:
            instability.fill(0.)
        # Use past innovations only: an observation cannot inflate its own variance.
        r = np.clip((bw/5)**2+.25*instability, 100., 14400.)
        variance[i] = r
        if state is not None:
            state = predicted
            cov = transition @ cov @ transition.T+process
            for j in range(3):
                gain = cov[:,j]/(cov[j,j]+r[j])
                state += gain*(obs[j]-state[j])
                h = np.eye(6)
                h[:,j] -= gain
                cov = h @ cov @ h.T + r[j]*gain[:,None]*gain
            instability = .8*instability+.2*innovation**2
            if np.any(np.diff(state[:3]) <= 0):
                state = None
        if state is None:
            instability.fill(0.)
            state = np.r_[obs,np.zeros(3)]
            cov = np.diag(np.r_[r,np.full(3,1e6)])
        states[i] = state
    return states,variance


@dataclass(frozen=True)
class Result:
    times: np.ndarray
    measured: np.ndarray
    bandwidth: np.ndarray
    states: np.ndarray
    orders: np.ndarray
    variance: np.ndarray


def evaluate(panel, bank, rule, temporal=True, adaptive=True, *, bands_only=False):
    orders, roots = bank.select(rule)
    f,b = observations(panel,roots,temporal,bands_only=bands_only)
    if adaptive:
        states,r = adaptive_filter(f,b,panel.dt)
    else:
        states = smooth(f,panel.dt)
        r = np.where(np.isfinite(f),400.,np.nan)
    return Result(panel.times,f,b,states,orders,r)


def analyze(samples, fs, frame_ms=30, hop_ms=10, *, model="Burg", rule="MDL",
            temporal=True, adaptive=True, bands_only=False):
    panel = prepare(samples,fs,frame_ms,hop_ms)
    return evaluate(panel,fit_bank(panel,model),rule,temporal,adaptive,bands_only=bands_only)
