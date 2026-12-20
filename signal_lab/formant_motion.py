"""4.7.2: paired pole geometry, independent of tracking and order selection."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .pole_models import ORDERS, fit_bank, prepare
from .robust_formants import candidates
from .vocal_tract import FS

BARRIERS = ("gate", "unresolved", "absent", "frequency", "wide", "narrow", "mixed", "support")


@dataclass(frozen=True)
class Pole:
    hz: float
    bw: float
    radius: float
    admitted: bool


def describe(roots, spectrum):
    """None denotes an unresolved row; an empty tuple is a resolved row."""
    if not np.isfinite(roots).all():
        if np.isfinite(roots).any():
            raise ValueError("Partially resolved polynomial")
        return None
    kept = set(candidates(roots, spectrum))
    z = roots[(roots.imag > 1e-7) & (abs(roots) < 1)]
    radius = abs(z)
    freq = FS*np.angle(z)/(2*np.pi)
    width = -FS*np.log(radius)/np.pi
    return tuple(Pole(float(f), float(b), float(r), (f, b) in kept)
                 for f, b, r in zip(freq, width, radius, strict=True))


def extract(audio, frames):
    """Independent audio-only bank; verify the union before scoring."""
    panel = prepare(audio, FS)
    bank = fit_bank(panel, "Burg")
    result = []
    for i, (periodic, frame) in enumerate(zip(panel.periodic, frames, strict=True)):
        if periodic != frame.periodic:
            raise ValueError("Periodicity mismatch")
        groups = {p: describe(bank.roots[p][i], panel.magnitude[i]) if periodic else None
                  for p in ORDERS}
        union = tuple(z for row in groups.values() for z in (row or ()))
        if not (np.array_equal(sorted(z.hz for z in union), sorted(frame.stable))
                and np.array_equal(sorted(z.hz for z in union if z.admitted), frame.admitted)):
            raise ValueError("Pole bank differs from 4.7.1")
        groups["union"] = union if any(row is not None for row in groups.values()) else None
        result.append(groups)
    return result


def anchor(row, target):
    return min((z for z in row or () if z.admitted and abs(z.hz-target) <= 100),
               key=lambda z: (abs(z.hz-target), z.hz, z.bw), default=None)


def barrier(row, target, periodic):
    if not periodic:
        return "gate"
    if row is None:
        return "unresolved"
    near = [z for z in row if abs(z.hz-target) <= 100]
    if not near:
        return "absent"
    band = [z for z in near if 100 <= z.hz <= 3750]
    if not band:
        return "frequency"
    if all(z.bw > 600 for z in band):
        return "wide"
    if all(z.bw < 10 for z in band):
        return "narrow"
    if not any(10 <= z.bw <= 600 for z in band):
        return "mixed"
    if any(z.admitted for z in band):
        raise ValueError("Admitted candidate is not a loss")
    return "support"


def nearest(row, pole):
    """No arbitrary tie-breaking for correspondence across polynomials."""
    best, distance = None, float("inf")
    for z in row or ():
        d = abs(z.hz-pole.hz)
        if d < distance:
            best, distance = z, d
        elif d == distance:
            best = None
    return best


def motion(clean, noisy, source):
    dest = nearest(noisy, source)
    if dest is None or nearest(clean, dest) is not source:
        return Counter(unpaired=1)
    df = dest.hz-source.hz
    dr = dest.radius-source.radius
    return Counter(pairs=1, delta_hz=df, abs_hz=abs(df), delta_deg=df*360/FS,
                   abs_deg=abs(df)*360/FS, delta_r=dr, abs_r=abs(dr),
                   delta_bw=dest.bw-source.bw, crossed=int(dest.bw > 600))


def convergence(left, right, noisy):
    """A shared intermediate peak is a signature, not identity of two roots."""
    if left is None or right is None or left.hz >= right.hz or noisy is None:
        return False, False, False
    mid = nearest(noisy, left)
    shared = (mid is not None and mid is nearest(noisy, right)
              and left.hz < mid.hz < right.hz
              and sum(left.hz-100 <= z.hz <= right.hz+100 for z in noisy) == 1)
    covers = shared and mid.bw/2 >= max(mid.hz-left.hz, right.hz-mid.hz)
    return True, shared, covers
