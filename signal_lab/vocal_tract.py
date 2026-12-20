"""Illustrative vowels, generated locally from a periodic source and three pole pairs."""
from dataclasses import dataclass

import numpy as np

from .sources import Audio

FS = 8000
# Design targets for demonstrations, not population averages or classification labels.
VOWELS = {
    "a": (750, 1350, 2600),
    "e": (490, 1900, 2650),
    "i": (290, 2250, 3050),
    "o": (510, 950, 2500),
    "u": (330, 820, 2350),
}
WIDTHS = (70, 100, 140)


@dataclass(frozen=True)
class Tract:
    start: tuple
    end: tuple
    bandwidths: tuple
    seconds: float

    def frequencies(self, times):
        fraction = np.clip(np.asarray(times)/self.seconds, 0, 1)[..., None]
        return (1-fraction)*np.array(self.start) + fraction*np.array(self.end)


def synthesize(start, end=None, *, widths=WIDTHS, f0=120., seconds=1., peak=.6):
    """Return audio and separate reference data. Resonances can glide over time."""
    end = start if end is None else end
    for point in (start,end):
        if (np.shape(point) != (3,) or not np.isfinite(point).all()
                or point[0] < 150 or point[-1] > 3600 or min(np.diff(point)) < 180):
            raise ValueError("Use three ordered frequencies from 150 to 3600 Hz, at least 180 Hz apart.")
    if np.shape(widths) != (3,) or not all(20 <= b <= 500 for b in widths):
        raise ValueError("Use three bandwidths from 20 to 500 Hz.")
    if not 70 <= f0 <= 400 or not .1 <= seconds <= 5 or not 0 < peak <= 1:
        raise ValueError("Use F0 70-400 Hz, 0.1-5 seconds and peak up to 1.")
    n = round(seconds*FS)
    tract = Tract(tuple(start),tuple(end),tuple(widths),n/FS)
    # Warm up the filter before the first sample. Harmonic sum = band-limited pulses.
    warm = FS//10
    t = np.arange(-warm,n)/FS
    phase = 2*np.pi*f0*t
    source = np.zeros_like(t)
    for k in range(1,int(np.ceil(FS/(2*f0)))):
        source += np.cos(k*phase)
    for i in range(1,len(t)):
        source[i] += .97*source[i-1]
    for centers,bw in zip(tract.frequencies(t).T,widths,strict=True):
        radius = np.exp(-np.pi*bw/FS)
        c = 2*radius*np.cos(2*np.pi*centers/FS)
        y1 = y2 = 0.
        for i,sample in enumerate(source):
            y = sample+c[i]*y1-radius**2*y2
            source[i] = y
            y2,y1 = y1,y
    x = source[warm:].copy()
    fade = np.sin(np.linspace(0,np.pi/2,FS//100))**2
    x[:len(fade)] *= fade
    x[-len(fade):] *= fade[::-1]
    x *= peak/np.max(np.abs(x))
    x.flags.writeable = False
    return Audio(x,FS,f"Source-filter / F0 {f0:g} Hz"), tract
