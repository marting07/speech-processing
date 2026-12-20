"""Stage 4.2. Causal assignment of observed Burg poles to three formant tracks."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

from .lpc_selection import select, track
from .pole_models import ORDERS, burg, fit_bank, information_scores, prepare
from .robust_formants import candidates, evaluate, Result
from .vocal_tract import FS

METHODS = ("Independent", "Consensus", "Fusion")
REFERENCES = ("Hybrid", "Feasible MDL", 8, "Single order")
MIN_GAP = 180


@lru_cache(maxsize=20)
def _triples(size):
    return np.array(list(combinations(range(size), 3)), dtype=int).reshape(-1, 3)


def support(freq, orders):
    """One soft vote per other order. Repeated poles cannot multiply a vote."""
    closeness = np.maximum(1 - abs(freq[:, None] - freq[None, :])/150, 0)
    votes = np.zeros(len(freq))
    for p in ORDERS:
        same = orders == p
        if same.any():
            votes += np.where(same, 0., closeness[:, same].max(axis=1))
    return votes


@dataclass(frozen=True)
class Pool:
    hz: np.ndarray
    bw: np.ndarray
    order: np.ndarray
    triples: np.ndarray
    local: np.ndarray
    consensus: np.ndarray


def pool(poles, spectrum, mdl):
    """Keep partial orders; enumerate only distinct, frequency-ordered triplets."""
    if len(poles) < 3:
        return None
    hz, bw, order = np.array(sorted(poles)).T
    order = order.astype(int)
    triples = _triples(len(hz))
    triples = triples[(np.diff(hz[triples], axis=1) >= MIN_GAP).all(axis=1)]
    if not len(triples):
        return None
    grid = np.arange(len(spectrum))*FS/(2*(len(spectrum)-1))
    delta = abs(grid[None, :]-hz[:, None])
    def power(radius):
        mask = delta <= radius
        return (mask @ (spectrum**2))/mask.sum(1)

    contrast = np.clip(power(100)/np.maximum(power(500), 1e-30), 0., 3.)
    penalty = np.clip((mdl-mdl.min())/20, 0., 2.)
    quality = bw/450 - .4*contrast + .4*penalty[np.searchsorted(ORDERS, order)]
    outside = (np.maximum(0, [150,500,1700]-hz[:,None])
               + np.maximum(0, hz[:,None]-[1050,2800,3500]))
    local = quality[:,None] + outside/100
    consensus = local - .6*support(hz,order)[:,None]
    return Pool(hz,bw,order,triples,local,consensus)


def choose(frame, method, prediction=None):
    """Minimize the sum of three per-formant costs subject to separation."""
    triples = frame.triples
    costs = frame.local if method == "Independent" else frame.consensus
    if method == "Single order":
        orders = frame.order[triples]
        triples = triples[(orders == orders[:, :1]).all(1)]
        if not len(triples):
            return None
    if method in ("Fusion","Single order") and prediction is not None:
        costs = costs + np.minimum(abs(frame.hz[:,None]-prediction)/150, 3.)
    score = costs[triples, np.arange(3)].sum(1)
    return triples[score.argmin()]


class Predictor:
    """Three independent position/velocity Kalman blocks with a common gap reset."""
    def __init__(self, dt):
        self.dt = dt
        self.prediction = None
        self.instability = np.zeros(3)

    def update(self, hz, bw):
        h = self.dt
        if self.prediction is not None:
            innovation = hz-self.prediction
            if abs(innovation).max() > 350:
                self.prediction = None
        if self.prediction is None:
            self.instability.fill(0.)
        r = np.clip((bw/5)**2 + .25*self.instability, 100., 14400.)
        if self.prediction is not None:
            # Entries of F P F^T + Q, with Q = 4e9 [h^2/2,h] [h^2/2,h]^T.
            xx = self.xx + 2*h*self.xv + h*h*self.vv + 1e9*h**4
            xv = self.xv + h*self.vv + 2e9*h**3
            vv = self.vv + 4e9*h*h
            kx, kv = xx/(xx+r), xv/(xx+r)
            position = self.prediction + kx*innovation
            self.velocity = self.velocity + kv*innovation
            self.xx, self.xv, self.vv = r*kx, r*kv, vv-kv*xv
            self.instability = .8*self.instability + .2*innovation**2
            if (np.diff(position) < MIN_GAP).any():
                self.prediction = None
        if self.prediction is None:
            position = hz
            self.velocity = np.zeros(3)
            self.xx, self.xv, self.vv = r, np.zeros(3), np.full(3,1e6)
            self.instability.fill(0.)
        self.prediction = position + h*self.velocity
        return np.concatenate((position,self.velocity)), r


def _pools(panel, bank):
    frames = panel.frames[panel.periodic]
    pools = [None]*len(panel.times)
    if len(frames):
        scores = information_scores(frames,dict(burg(frames)))["MDL"]
        for i, mdl in zip(np.flatnonzero(panel.periodic),scores,strict=True):
            spectrum = panel.magnitude[i]
            poles = [(f,b,p) for p in ORDERS
                     for f,b in candidates(bank.roots[p][i],spectrum)]
            pools[i] = pool(poles,spectrum,mdl)
    return pools


def follow(panel, pools, method):
    n = len(panel.times)
    measured = np.full((n,3),np.nan)
    bandwidth = np.full_like(measured,np.nan)
    orders = np.zeros((n,3),int)
    states = np.full((n,6),np.nan)
    variance = np.full_like(measured,np.nan)
    tracker = Predictor(panel.dt)
    for i, frame in enumerate(pools):
        pick = None if frame is None else choose(frame,method,tracker.prediction)
        if pick is None:
            tracker = Predictor(panel.dt)
            continue
        measured[i], bandwidth[i], orders[i] = frame.hz[pick], frame.bw[pick], frame.order[pick]
        states[i], variance[i] = tracker.update(measured[i],bandwidth[i])
    return Result(panel.times,measured,bandwidth,states,orders,variance)


def compare(samples, fs, frame_ms=30, hop_ms=10, *, methods=METHODS+REFERENCES):
    """Only audio and analysis settings enter the estimator. Orders are [frame, formant]."""
    if not methods or any(m not in METHODS+REFERENCES for m in methods):
        raise ValueError("Unknown multi-order method.")
    panel = prepare(samples,fs,frame_ms,hop_ms)
    bank = fit_bank(panel,"Burg")
    pools = _pools(panel,bank)
    previous = None
    results = {}
    for m in methods:
        if m in METHODS or m=="Single order":
            results[m] = follow(panel,pools,m)
            continue
        if m==8:
            fit = evaluate(panel,bank,8)
        else:
            if previous is None:
                previous = select(panel,bank)
            fit = track(panel,bank,previous.orders[m])
        orders = np.repeat(fit.orders[:,None],3,axis=1)
        orders[~np.isfinite(fit.measured).all(1)] = 0
        results[m] = Result(fit.times,fit.measured,fit.bandwidth,fit.states,orders,fit.variance)
    return results
