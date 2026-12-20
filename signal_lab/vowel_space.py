"""Stage 4.3: observed vowel-like windows and per-token formant summaries."""
import numpy as np

from .formants import analysis_audio
from .multiorder import compare
from .pitch import _curves
from .vocal_tract import FS

METHODS = ("Fusion", "Hybrid", 8)
VOWELS = tuple("aeiou")
FRAME, HOP = 240, 80


def nucleus(x, region="any"):
    """Find five adjacent periodic frames without inspecting LPC predictions."""
    if region not in ("first","last","any"):
        raise ValueError("Unknown temporal region.")
    starts = np.arange(0, len(x)-FRAME+1, HOP)
    if len(starts) < 5:
        return None
    frames = x[starts[:,None]+np.arange(FRAME)]
    frames -= frames.mean(axis=1,keepdims=True)
    energy = (frames**2).mean(1)
    if energy.max() < 1e-8:
        return None
    active = energy >= .01*energy.max()
    ac,_ = _curves(frames,100)
    periodicity = ac[:,16:].max(1)
    voiced = active & (periodicity >= .5)
    indices = np.arange(len(starts)-4)[:,None]+np.arange(5)
    valid = voiced[indices].all(1)
    first,last = np.flatnonzero(active)[[0,-1]]
    midpoint = (first+last)/2
    if region == "first":
        valid &= indices[:,2] <= midpoint
    elif region == "last":
        valid &= indices[:,2] >= midpoint
    if not valid.any():
        return None
    score = (energy*periodicity)[indices].mean(1)
    i = np.where(valid,score,-np.inf).argmax()
    return int(starts[i]), int(starts[i+4]+FRAME)


def estimate(x, bounds, methods=METHODS):
    """Analyze identical windows, with up to 100 ms of left context for each tracker."""
    start,end = bounds
    if not 0 <= start < end <= len(x) or end-start < FRAME:
        raise ValueError("Choose a complete interval of at least 30 ms.")
    left = max(0,start-10*HOP)
    left += (start-left) % HOP
    fits = compare(x[left:end],FS,methods=methods)
    skip = (start-left)//HOP
    return {m:r.states[skip:,:3].copy() for m,r in fits.items()}


def token(frames):
    """Require a strict majority of complete frames and at least three."""
    complete = frames[np.isfinite(frames).all(1)]
    if len(complete) < 3 or len(complete)*2 <= len(frames):
        return None
    return np.median(complete,axis=0)


def inspect(samples, fs, method, region="any"):
    x = analysis_audio(samples,fs)
    bounds = nucleus(x,region)
    if bounds is None:
        return None
    frames = estimate(x,bounds,(method,))[method]
    return bounds,frames,token(frames)
