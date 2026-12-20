"""4.4.7: short-window spectra of separately annotated /u/ and /n/ at 8 kHz."""
from math import isclose

import numpy as np

from .transforms import fft, window
from .uno_short import WIDTHS, change, profile, windows


def regions(samples, u, n, width):
    """Return disjoint sample slices. A is the matched control and G is unlabelled."""
    if width not in WIDTHS:
        raise ValueError("Unsupported width")
    if u is None or n is None:
        return {}
    if not 0 <= u[0] < u[1] <= n[0] < n[1] <= samples/8:
        raise ValueError("Invalid or overlapping regions")
    if n[1]-n[0] < width:
        return {}
    parts = windows(samples, u, n[0], width)
    if not parts:
        return {}
    out = dict(zip(("U", "N", "A"), parts))
    if n[0]-u[1] >= width:
        start = (u[1]+n[0]-width)*4
        out["G"] = slice(start, start+width*8)
    return out


def spectrum(frame):
    """Keep the frozen proportions and recover unnormalized band power separately."""
    frozen = profile(frame)
    if frozen is None:
        return None
    x = np.asarray(frame, dtype=float)
    tapered = (x-x.mean())*window("Hamming", len(x))
    bins = fft(np.pad(tapered, (0, 256-len(x))))[:128]
    power = (abs(bins)**2).reshape(16, 8).sum(axis=1)
    if not np.allclose(power/power.sum(), frozen[1], atol=1e-12, rtol=0):
        raise ValueError("Different 4.4.6 spectrum")
    return frozen, power


def contrast(first, second):
    before, p = first
    after, q = second
    pp = 100*(after[1]-before[1])
    tv = change(before, after)["spectral_tv"]
    if abs(pp.sum()) > 1e-10 or not isclose(abs(pp).sum()/200, tv, abs_tol=1e-12):
        raise ValueError("Inconsistent band redistribution")
    valid = (p > 0) & (q > 0)
    db = np.full(16, np.nan)
    db[valid] = 10*(np.log10(q[valid])-np.log10(p[valid]))
    # Exploratory pooled 500-1000 Hz check: add powers, not decibels.
    low, high = p[2:4].sum(), q[2:4].sum()
    pooled = float(10*np.log10(high/low)) if low > 0 and high > 0 else None
    return dict(pp=pp, db=db, tv=tv, pooled_db=pooled)


def measure(samples, slices):
    frames = {k: spectrum(samples[s]) for k, s in slices.items()}
    if frames.get("U") is None or frames.get("N") is None:
        return {}
    u, n = frames["U"], frames["N"]
    out = {"UN": contrast(u, n)}
    if frames.get("G") is not None:
        out["UG"] = contrast(u, frames["G"])
        out["GN"] = contrast(frames["G"], n)
    if frames.get("A") is not None:
        out["AU"] = contrast(frames["A"], u)
    return out
