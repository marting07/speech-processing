"""Framewise pitch estimators. No speech model, temporal smoothing or reference F0."""
from dataclasses import dataclass

import numpy as np

from .transforms import fft, ifft, window

METHODS = ("Autocorrelation", "AMDF", "Cepstrum", "YIN")


@dataclass(frozen=True)
class Tracks:
    centers: np.ndarray     # local time, seconds
    hz: np.ndarray          # method x frame; NaN = no periodic estimate
    bounds: tuple[float, float]


def _differences(x, limit):
    """Equal support for all lags, including one neighbor for interpolation."""
    width = len(x)-limit
    shifted = np.lib.stride_tricks.sliding_window_view(x, width)[1:]
    delta = shifted-x[:width]
    squared = np.sum(delta*delta, axis=1)
    cmnd = np.ones(limit+1)
    cumulative = np.cumsum(squared)
    np.divide(squared*np.arange(1,limit+1), cumulative, out=cmnd[1:], where=cumulative>0)
    amdf = np.empty(limit+1)
    amdf[0] = 0
    amdf[1:] = np.mean(np.abs(delta), axis=1)
    return amdf, cmnd


def _period(curve, lo, hi, threshold, preference, *, minimum=False, first=False):
    """Choose a local extremum and refine its lag by a three-point parabola."""
    y = -curve if minimum else curve
    middle = y[lo:hi+1]
    peaks = np.flatnonzero((middle > y[lo-1:hi]) & (middle >= y[lo+1:hi+2]))+lo
    if not len(peaks):
        return np.nan
    cutoff = -threshold if minimum else threshold
    if not first:
        cutoff = max(cutoff, y[peaks].max()-preference)
    candidates = peaks[y[peaks] >= cutoff]
    if not len(candidates):
        return np.nan
    i = candidates[0]
    a, b, c = y[i-1:i+2]
    return i + .5*(a-c)/(a-2*b+c)


def _curves(frames, limit):
    """Linear normalized autocorrelation and regularized real cepstrum."""
    n = frames.shape[1]
    size = 1 << (2*n-1).bit_length()
    padded = np.zeros((len(frames),size))
    padded[:,:n] = frames
    power = np.abs(fft(padded))**2
    ac = ifft(power).real[:,:limit+1]
    prefix = np.zeros((len(frames),n+1))
    prefix[:,1:] = np.cumsum(frames**2,axis=1)
    energies = prefix[:,n-limit:n+1][:,::-1]*(prefix[:,n:]-prefix[:,:limit+1])
    ac /= np.sqrt(np.maximum(energies,1e-24))
    padded[:,:n] *= window("Hann",n)
    magnitude = np.abs(fft(padded))
    peak = magnitude.max(axis=1,keepdims=True)
    background = np.maximum(np.median(magnitude,axis=1,keepdims=True),1e-12)
    # Lifter input: subtract a common log floor so noise bins cannot dominate.
    floor = np.maximum(.15*peak,2.5*background)
    cep = ifft(np.log(np.maximum(magnitude/floor,1.))).real[:,:limit+1]
    cep /= np.maximum(cep[:,:1],1e-12)
    cep[peak[:,0] < 4.5*background[:,0]] = 0
    return ac, cep


def track(samples, fs, frame_ms=30, hop_ms=10, f_min=80., f_max=500.):
    """Analyze complete mono frames, requiring at least two periods per frame."""
    x = np.asarray(samples)
    if (x.ndim != 1 or not np.isrealobj(x) or not np.isfinite(x).all()
            or not 8000 <= fs <= 48000 or not 20 <= frame_ms <= 40
            or not 5 <= hop_ms <= 15 or not 0 < f_min < f_max < fs/2):
        raise ValueError("Invalid mono signal, framing or F0 range.")
    n, hop = round(fs*frame_ms/1000), round(fs*hop_ms/1000)
    low = max(f_min, 2*fs/n)
    lo, hi = int(np.floor(fs/f_max)), int(np.ceil(fs/low))
    if lo >= hi or low >= f_max:
        raise ValueError("F0 interval too narrow for this frame.")
    starts = np.arange(0,len(x)-n+1,hop)
    hz = np.full((len(METHODS),len(starts)),np.nan)
    for start in range(0,len(starts),32):
        offsets = starts[start:start+32]
        frames = x[offsets[:,None]+np.arange(n)].astype(float)
        frames -= frames.mean(axis=1,keepdims=True)
        ac, cep = _curves(frames,hi+1)
        for j, frame in enumerate(frames):
            if frame @ frame <= n*1e-12:
                continue
            amdf, cmnd = _differences(frame,hi+1)
            scale = amdf[1:].mean()
            if scale == 0:
                continue
            yin = _period(cmnd,lo,hi,.15,0.,minimum=True,first=True)
            if not np.isfinite(yin):
                yin = _period(cmnd,lo,hi,.50,0.,minimum=True)
            periods = np.array([
                _period(ac[j],lo,hi,.5,.06),
                _period(amdf/scale,lo,hi,.65,.08,minimum=True),
                _period(cep[j],lo,hi,.15,.03),
                yin,
            ])
            # Permit half a sample of interpolation error at the two endpoints.
            valid = (periods >= fs/f_max-.5) & (periods <= fs/low+.5)
            hz[valid,start+j] = np.clip(fs/periods[valid],low,f_max)
    return Tracks((starts+(n-1)/2)/fs,hz,(low,f_max))
