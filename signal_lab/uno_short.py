"""4.4.6: disjoint short windows around a marked /u/ nucleus at 8 kHz."""
from math import log10

import numpy as np

from .transforms import fft, window

WIDTHS = (10, 15, 20)
METRICS = ("spectral_tv", "energy_db", "periodicity")


def windows(samples, bounds, post, width):
    """Return sample slices: last interior, posterior, optional earlier interior."""
    if width not in WIDTHS:
        raise ValueError("Unsupported width")
    if bounds is None:
        return ()
    lo, hi = bounds
    if not 0 <= lo < hi <= post <= samples/8:
        raise ValueError("Invalid temporal annotation")
    if hi-lo < width or (post+width)*8 > samples:
        return ()
    inside = slice((hi-width)*8, hi*8)
    after = slice(post*8, (post+width)*8)
    # Skip the uncertainty gap on both sides of the last interior window.
    earlier_end = hi-width-(post-hi)
    if earlier_end-width < lo:
        return inside, after
    return inside, after, slice((earlier_end-width)*8, earlier_end*8)


def profile(samples):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or len(x) not in (80, 120, 160) or not np.isfinite(x).all():
        raise ValueError("Expected finite 10, 15 or 20 ms mono frame")
    x = x-x.mean()
    power = float(x @ x / len(x))
    if power <= 1e-12:
        return None
    spectrum = fft(np.pad(x*window("Hamming", len(x)), (0, 256-len(x))))
    bands = (abs(spectrum[:128])**2).reshape(16, 8).sum(axis=1)
    correlations = []
    for lag in range(16, 41):
        left, right = x[:-lag], x[lag:]
        scale = np.sqrt((left @ left)*(right @ right))
        if scale == 0:
            break
        correlations.append(float((left @ right)/scale))
    periodicity = max(correlations) if len(correlations) == 25 else None
    return power, bands/bands.sum(), periodicity


def change(first, second):
    if first is None or second is None:
        return dict.fromkeys(METRICS)
    p, q = first[2], second[2]
    return dict(spectral_tv=float(abs(second[1]-first[1]).sum()/2),
                energy_db=10*log10(second[0]/first[0]),
                periodicity=q-p if p is not None and q is not None else None)


def measure(samples, slices):
    if not slices:
        return {}
    inside, post, *earlier = [profile(samples[s]) for s in slices]
    out = {"pair": change(inside, post)}
    if earlier:
        out["control"] = change(earlier[0], inside)
    return out
