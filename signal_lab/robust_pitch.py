"""Experimental F0 tracking. Uses the original numerical kernels, not model state."""
from dataclasses import dataclass

import numpy as np

from .pitch import METHODS, _curves, _differences, _period

WINDOWS_MS = (20, 30, 40, 60)
ESTIMATORS = METHODS + ("YIN+", "Fusion", "Voiced", "Kalman")


@dataclass(frozen=True)
class Tracking:
    centers: np.ndarray
    estimates: np.ndarray  # ESTIMATORS x frames; NaN for abstention
    fallback: np.ndarray  # YIN did not find an early, sufficiently deep minimum
    support: np.ndarray   # number of agreeing estimators in fusion
    velocity: np.ndarray  # Hz/s; NaN when no measurement
    bounds: tuple[float, float]


def yin_periods(cmnd, lo, hi):
    """Record the historical decision and vary only its fallback selector."""
    first = _period(cmnd, lo, hi, .15, 0., minimum=True, first=True)
    if np.isfinite(first):
        return first, first, False
    old = _period(cmnd, lo, hi, .50, 0., minimum=True)
    # Prefer the first comparable dip over an almost equally deep subharmonic.
    new = _period(cmnd, lo, hi, .50, .09, minimum=True)
    return old, new, True


def consensus(hz):
    """Median in log frequency of the largest cluster within 100 cents."""
    values = np.sort(np.log2(hz[np.isfinite(hz)]))
    if not len(values):
        return np.nan, 0
    distances = np.abs(values[:,None]-values)
    near = distances <= 100/1200
    # Break ties by dispersion, then by higher F0 (shorter period).
    best = max(range(len(values)), key=lambda j: (
        int(near[j].sum()), -distances[j,near[j]].sum(), values[j]))
    cluster = values[near[best]]
    return 2**np.median(cluster), len(cluster)


def voiced(hz, support, ac, fs, *, rescue_frame=None):
    """Require periodic evidence at the proposed lag, even for spectral candidates."""
    if not np.isfinite(hz):
        return np.nan
    lag = round(fs/hz)
    strength = max(ac[lag-1:lag+2])
    if strength >= (.22 if support >= 2 else .36):
        return hz
    if rescue_frame is not None and strength >= .10:
        # Normalized single-frequency periodogram at the candidate, not at the truth.
        phase = (-2j*np.pi*hz/fs)*np.arange(len(rescue_frame))
        power = abs(rescue_frame @ np.exp(phase))**2
        if 2*power >= .10*len(rescue_frame)*(rescue_frame @ rescue_frame):
            return hz
    return np.nan


class PitchKalman:
    """Causal constant-velocity filter. Q is acceleration variance, R is Hz squared."""

    def __init__(self, dt, q=1e8, r=9.):
        if not np.isfinite([dt,q,r]).all() or dt <= 0 or q <= 0 or r <= 0:
            raise ValueError("Expected finite positive dt, Q and R.")
        self.F = np.array([[1.,dt],[0.,1.]])
        g = np.array([.5*dt*dt,dt])
        self.Q = q*g[:,None]*g
        self.r = r
        self.state = None
        self.cov = None

    def step(self, observation):
        if np.isnan(observation):
            self.state = self.cov = None
            return np.nan, np.nan
        if not np.isfinite(observation) or observation <= 0:
            raise ValueError("Expected positive frequency or NaN.")
        if self.state is not None:
            predicted = self.F @ self.state
            prior = self.F @ self.cov @ self.F.T + self.Q
            innovation = observation-predicted[0]
            # Treat large discontinuities as new onsets, not extreme velocities.
            if abs(innovation) <= max(25.,.18*observation):
                gain = prior[:,0]/(prior[0,0]+self.r)
                self.state = predicted+gain*innovation
                # Joseph covariance update keeps the two-state covariance symmetric.
                update = np.eye(2)
                update[:,0] -= gain
                self.cov = update @ prior @ update.T + self.r*gain[:,None]*gain
                return tuple(self.state)
        self.state = np.array([observation,0.])
        self.cov = np.diag([self.r,250000.])
        return tuple(self.state)


def track_robust(samples, fs, frame_ms=30, hop_ms=10, *, q=1e8, r=9., spectral=False):
    """Compare on full frames. All estimates are made without access to truth."""
    x = np.asarray(samples)
    if (x.ndim != 1 or x.dtype.kind not in "fiu" or not np.isfinite(x).all()
            or not 8000 <= fs <= 48000 or frame_ms not in WINDOWS_MS
            or not 5 <= hop_ms <= 15):
        raise ValueError("Invalid audio, pitch frame or hop.")
    n, hop = round(fs*frame_ms/1000), round(fs*hop_ms/1000)
    kalman = PitchKalman(hop/fs,q,r)
    low = max(80.,2*fs/n)
    lo, hi = int(np.floor(fs/500)), int(np.ceil(fs/low))
    starts = np.arange(0,len(x)-n+1,hop)
    hz = np.full((len(ESTIMATORS),len(starts)),np.nan)
    fallback = np.zeros(len(starts),bool)
    support = np.zeros(len(starts),int)
    velocity = np.full(len(starts),np.nan)
    for start in range(0,len(starts),32):
        offsets = starts[start:start+32]
        frames = x[offsets[:,None]+np.arange(n)].astype(float)
        frames -= frames.mean(axis=1,keepdims=True)
        ac, cep = _curves(frames,hi+1)
        for j, frame in enumerate(frames):
            i = start+j
            if frame @ frame > n*1e-12:
                amdf, cmnd = _differences(frame,hi+1)
                old, new, fallback[i] = yin_periods(cmnd,lo,hi)
                periods = np.array([
                    _period(ac[j],lo,hi,.5,.06),
                    _period(amdf/amdf[1:].mean(),lo,hi,.65,.08,minimum=True),
                    _period(cep[j],lo,hi,.15,.03),
                    old, new,
                ])
                valid = (periods >= fs/500-.5) & (periods <= fs/low+.5)
                hz[:5,i][valid] = np.clip(fs/periods[valid],low,500.)
                # YIN and YIN+ are paired alternatives, never two votes.
                hz[5,i],support[i] = consensus(hz[[0,1,2,4],i])
                hz[6,i] = voiced(hz[5,i],support[i],ac[j],fs,
                                 rescue_frame=frame if spectral else None)
            hz[7,i], velocity[i] = kalman.step(hz[6,i])
    return Tracking((starts+(n-1)/2)/fs,hz,fallback,support,velocity,(low,500.))
