"""6.1: deterministic mixtures shared by the benchmark and desktop demo."""
from dataclasses import dataclass

import numpy as np

from . import controlled_speech as speech
from .sources import _noise

NOISES = ("white", "colored")
LEVELS = (0, 10, 20)
PANELS = (("clean", None), *((kind, db) for kind in NOISES for db in LEVELS))


@dataclass(frozen=True)
class Pair:
    clean: np.ndarray
    mixture: np.ndarray
    calibration: np.ndarray


def _unit(n, seed, kind):
    x = _noise(n+160, seed)
    if kind == "colored":
        for i in range(1, len(x)):
            x[i] += .85*x[i-1]
    x = x[160:]
    x -= x.mean()
    return x/np.sqrt(np.mean(x*x))


def panel(index, condition):
    dry = speech.synthesize(condition, 470001+index)
    rms = np.sqrt(np.mean(dry*dry))
    cases = {("clean", None): (dry, np.zeros(3200))}
    for kind in NOISES:
        noise = _unit(len(dry), 610001+index, kind)
        calibration = _unit(3200, 620001+index, kind)
        for db in LEVELS:
            scale = rms*10**(-db/20)
            cases[kind, db] = (dry+scale*noise, scale*calibration)
    gain = .9/max(np.max(abs(x)) for pair in cases.values() for x in pair)
    clean = gain*dry
    clean.flags.writeable = False
    return {key: Pair(clean, gain*mix, gain*noise) for key, (mix, noise) in cases.items()}
