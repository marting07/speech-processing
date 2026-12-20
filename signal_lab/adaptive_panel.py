"""6.3: controlled primary and synchronous auxiliary channels for adaptive filters."""
from dataclasses import dataclass

import numpy as np

from . import controlled_speech as speech
from .enhancement_panel import LEVELS, NOISES, _unit

CHANNEL = (0., 0., .8, -.32, .12, 0., 0., .23)
ARMS = ("synchronous", "independent")
BLOCK = 320


@dataclass(frozen=True)
class Pair:
    clean: np.ndarray
    mixture: np.ndarray
    reference: np.ndarray
    independent: np.ndarray

    def auxiliary(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown auxiliary channel")
        return self.reference if arm == "synchronous" else self.independent


def propagate(reference):
    noise = np.zeros(len(reference))
    for lag, coefficient in enumerate(CHANNEL):
        if coefficient and lag < len(noise):
            noise[lag:] += coefficient*reference[:len(noise)-lag]
    return noise


def panel(index, condition):
    dry = speech.synthesize(condition, 470001+index)
    cases = {}
    for kind in NOISES:
        ref = _unit(len(dry), 630001+index, kind)
        independent = _unit(len(dry), 640001+index, kind)
        noise = propagate(ref)
        noise *= np.sqrt((dry @ dry)/(noise @ noise))
        for level in LEVELS:
            cases[kind, level] = (dry+noise*10**(-level/20), ref, independent)
    peak = max(np.max(abs(mix)) for mix, _, _ in cases.values())
    gain = .9/max(peak, np.max(abs(dry)))
    clean = gain*dry
    result = {}
    for key, (mix, ref, independent) in cases.items():
        scaled = gain*mix
        for samples in (clean, scaled, ref, independent):
            samples.flags.writeable = False
        result[key] = Pair(clean, scaled, ref, independent)
    return result


@dataclass(frozen=True)
class Responses:
    samples: np.ndarray
    voice: np.ndarray
    residual: np.ndarray


def responses(pair, arm, factory):
    """Diagnostic replays with the same auxiliary channel and three fresh states."""
    aux = pair.auxiliary(arm)
    samples = factory().process(pair.mixture, aux).samples
    voice = factory().process(pair.clean, aux).samples
    residual = factory().process(pair.mixture-pair.clean, aux).samples
    return Responses(samples, voice, residual)


def attenuation(noise, residual):
    return 10*np.log10((noise @ noise)/(residual @ residual))


def curve(noise, residual):
    return np.array([attenuation(a, b) for a, b in zip(noise.reshape(-1, BLOCK),
                                                      residual.reshape(-1, BLOCK), strict=True)])
