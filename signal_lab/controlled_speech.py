"""4.7: deterministic consonant-like onsets and a time-varying three-pole-pair tract."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from .sources import _noise
from .vocal_tract import FS, VOWELS, WIDTHS

ONSET = 640
STEADY = 1280
LENGTH = 2560
LOCI = {"frication": (300, 1800, 2900), "burst": (300, 950, 2200)}
SNR = (None, 20, 10)


@dataclass(frozen=True)
class Condition:
    vowel: str
    onset: str
    length_ratio: float
    pitch: int
    width_ratio: float
    entry_db: int

    def __post_init__(self):
        if (self.vowel not in VOWELS or self.onset not in LOCI
                or self.length_ratio not in (.9, 1., 1.1) or self.pitch not in (115, 205)
                or self.width_ratio not in (1., 1.6) or self.entry_db not in (0, -12)):
            raise ValueError("Outside the registered 4.7 design")

    def parameters(self, samples):
        """Instantaneous center and bandwidth in Hz at (possibly fractional) samples."""
        t = np.asarray(samples, dtype=float)
        phase = np.clip((t-ONSET)/(STEADY-ONSET), 0., 1.)
        blend = (.5-.5*np.cos(np.pi*phase))[..., None]
        centers = ((1-blend)*np.array(LOCI[self.onset])+blend*np.array(VOWELS[self.vowel]))
        widths = np.array(WIDTHS)*self.width_ratio*(1.25-.25*blend)
        return centers/self.length_ratio, widths

    def reference(self, times):
        samples = np.asarray(times)*FS
        hz, _ = self.parameters(samples)
        valid = (samples >= ONSET) & (samples < LENGTH)
        return np.where(valid[..., None], hz, np.nan)


def conditions():
    for args in product("aeiou", LOCI, (.9, 1., 1.1), (115, 205), (1., 1.6), (0, -12)):
        yield Condition(*args)


def resonator(source, frequency, width):
    """Second order section with instantaneous poles r exp(±i theta)."""
    radius = np.exp(-np.pi*np.asarray(width)/FS)
    feedback = 2*radius*np.cos(2*np.pi*np.asarray(frequency)/FS)
    y = np.empty_like(source, dtype=float)
    old = older = 0.
    for i, x in enumerate(source):
        y[i] = x+feedback[i]*old-radius[i]**2*older
        older, old = old, y[i]
    return y


def _unit_rms(x):
    return x/np.sqrt(np.mean(x*x))


def _consonant(kind, seed):
    noise = np.diff(_noise(ONSET+1, seed))
    t = np.arange(ONSET)/FS
    if kind == "frication":
        return .3*_unit_rms(noise)*np.sin(np.pi*t/(ONSET/FS))**2
    # Initial closure, then 20 ms decaying release, tapered at the boundary.
    u = np.maximum(t-.060, 0.)
    return .7*_unit_rms(noise)*np.exp(-u/.008)*np.sin(np.pi*u/.020)


def synthesize(condition, seed):
    """Dry signal. No estimator is involved in choosing source or filter parameters."""
    warm = FS//20
    indices = np.arange(ONSET-warm, LENGTH)
    t = (indices-ONSET)/FS
    duration = (LENGTH-ONSET)/FS
    # Integral of a linear F0 sweep. Continue at the initial F0 during warm-up.
    cycles = condition.pitch*(1.05*t-.05*np.maximum(t, 0.)**2/duration)
    harmonics = int((FS/2-1)/(condition.pitch*1.05))
    source = np.zeros_like(t)
    for k in range(1, harmonics+1):
        source += np.cos(2*np.pi*k*cycles)
    for i in range(1, len(source)):
        source[i] += .97*source[i-1]
    centers, widths = condition.parameters(indices)
    for f, bw in zip(centers.T, widths.T, strict=True):
        source = resonator(source, f, bw)

    voiced = source[warm:]
    voiced /= np.sqrt(np.mean(voiced[STEADY-ONSET:]**2))
    progress = np.minimum(1., np.arange(len(voiced))/(STEADY-ONSET))
    voiced *= 10**(condition.entry_db*(1-progress)/20)
    fade = np.sin(np.linspace(0, np.pi/2, FS//100))**2
    voiced[:len(fade)] *= fade
    voiced[-len(fade):] *= fade[::-1]
    return np.concatenate((_consonant(condition.onset, seed), voiced))


def stimuli():
    """The three SNR versions share the same dry source, noise draw and gain."""
    for i, condition in enumerate(conditions()):
        dry = synthesize(condition, 470001+i)
        noise = _noise(LENGTH, 480001+i)
        noise -= noise.mean()
        noise *= np.sqrt(np.mean(dry[ONSET:]**2)/np.mean(noise[ONSET:]**2))
        versions = [dry if snr is None else dry+noise*10**(-snr/20) for snr in SNR]
        gain = .9/max(np.max(abs(x)) for x in versions)
        for snr, wave in zip(SNR, versions, strict=True):
            audio = gain*wave
            if not np.isfinite(audio).all() or abs(audio).max() > 1.:
                raise ArithmeticError("Invalid synthetic signal")
            if snr is not None:
                actual = 10*np.log10(np.mean(dry[ONSET:]**2)/np.mean((wave-dry)[ONSET:]**2))
                if abs(actual-snr) > 1e-8:
                    raise ArithmeticError("SNR mismatch")
            audio.flags.writeable = False
            yield condition, snr, audio
