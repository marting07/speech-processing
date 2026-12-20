"""6.2: offline Wiener filter on the frozen 6.1 spectral grid."""
import numpy as np

from . import spectral_subtraction as ss


def _gain(power, background):
    # Estimate mixture power from adjacent frames, retaining edge weight.
    padded = np.pad(power, ((1, 1), (0, 0)), mode="edge")
    local = (padded[:-2] + 2*power + padded[2:]) / 4
    speech = np.maximum(local-background, 0.)
    total = speech + background
    ratio = np.divide(speech, total, out=np.ones_like(speech), where=total > 0)
    return np.maximum(ss.FLOOR, ratio)


def enhance(mixture, calibration):
    """Use only the mixture and a separate stationary noise sample, both at 8 kHz."""
    mix = ss._analyze(mixture, 1)
    noise = ss._analyze(calibration, 400)
    centers = np.arange(len(noise.bins))*ss.HOP
    complete = (centers >= ss.FRAME//2) & (centers+ss.FRAME//2 <= noise.length)
    background = np.mean(abs(noise.bins[complete, :ss.BINS])**2, axis=0)
    gain = _gain(abs(mix.bins[:, :ss.BINS])**2, background)
    return ss.Estimate(ss._synthesize(mix, gain), gain)
