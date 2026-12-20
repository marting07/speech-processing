"""4.8.7: conjugate-pair counts and acoustic diagnostics, not tracking."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .formant_energy import GRID, db, power, spectra
from .formant_motion import anchor, barrier, describe, nearest
from .pole_models import FS, ORDERS, fit_bank, prepare


def count_pairs(roots):
    """Validate the conjugate multiset of a real polynomial, independent of stability."""
    if not np.isfinite(roots).all():
        if not np.isnan(roots).all():
            raise ValueError("Partially resolved polynomial")
        return None
    upper = roots[roots.imag > 1e-7]
    lower = list(roots[roots.imag < -1e-7])
    if len(upper) != len(lower):
        raise ArithmeticError("Unbalanced conjugate roots")
    for z in upper:
        j = int(np.argmin(abs(np.asarray(lower)-z.conjugate())))
        if abs(lower.pop(j)-z.conjugate()) > 1e-6:
            raise ArithmeticError("Unmatched conjugate root")
    return len(upper)


@dataclass(frozen=True)
class Bank:
    times: np.ndarray
    periodic: np.ndarray
    rows: list
    pairs: list
    spectrum: np.ndarray


def extract(audio):
    panel = prepare(audio, FS)
    roots = fit_bank(panel, "Burg").roots
    spectrum = spectra(audio)[1]
    if not np.allclose(abs(spectrum), panel.magnitude, atol=1e-11, rtol=1e-10):
        raise ArithmeticError("Inconsistent pre-emphasized spectra")
    rows, pairs = [], []
    for i, valid in enumerate(panel.periodic):
        counts, poles = {}, {}
        for p in ORDERS:
            counts[p] = count_pairs(roots[p][i]) if valid else None
            poles[p] = describe(roots[p][i], panel.magnitude[i]) if valid else None
        poles["union"] = (tuple(z for row in poles.values() for z in row or ())
                          if any(row is not None for row in poles.values()) else None)
        rows.append(poles)
        pairs.append(counts)
    return Bank(panel.times, panel.periodic, rows, pairs, spectrum)


def topology(clean, noisy, i, order):
    a, b = clean.pairs[i][order], noisy.pairs[i][order]
    c = Counter(frames=1)
    if not (clean.periodic[i] and noisy.periodic[i]):
        c["gate"] = 1
    elif a is None or b is None:
        c["unresolved"] = 1
    else:
        c.update(comparable=1, clean_pairs=a, noisy_pairs=b, fewer=int(a > b),
                 same=int(a == b), more=int(b > a), removed=max(0, a-b), added=max(0, b-a),
                 clean_real=order-2*a, noisy_real=order-2*b)
    return c


def correspondence(clean, noisy, source, target):
    dest = nearest(noisy, source)
    if dest is None or nearest(clean, dest) is not source:
        return Counter(unpaired=1)
    df = dest.hz-source.hz
    dr = dest.radius-source.radius
    angular = abs(dest.hz-target) > 100
    wide = dest.bw > 600
    category = ("both" if wide else "angle_only") if angular else ("width_only" if wide else "neither")
    return Counter(pairs=1, delta_hz=df, abs_hz=abs(df), delta_deg=df*360/FS,
                   abs_deg=abs(df)*360/FS, delta_r=dr, abs_r=abs(dr),
                   delta_bw=dest.bw-source.bw, crossed=int(wide), **{category: 1})


def coverage(clean, noisy, target, periodic):
    """Separate the fate of a clean anchor from coverage by any noisy pole."""
    src = anchor(clean, target)
    dst = anchor(noisy, target)
    had, has = src is not None, dst is not None
    c = Counter(frames=1, clean=int(had), noisy=int(has), retained=int(had and has),
                gained=int(has and not had), lost=int(had and not has))
    if had and not has:
        c[barrier(noisy, target, periodic)] = 1
    return c, src


def acoustic(clean, noisy, hz):
    """Same window and fixed pole frequency for the clean and noise components."""
    distance = abs(GRID-hz)
    local = distance <= 180
    magnitude = abs(noisy)
    peak = magnitude[local].max()
    floor = magnitude.max()*10**(-45/20)
    clean_energy = power(clean)[local].sum()
    noise_energy = power(noisy-clean)[local].sum()
    contrast = db((magnitude[distance <= 100]**2).mean(),
                  (magnitude[distance <= 500]**2).mean())
    return dict(supported=int(peak >= floor), support_db=float(db(peak**2, magnitude.max()**2)),
                contrast_db=float(contrast), local_snr_db=float(db(clean_energy, noise_energy)))


def continuity(rows, ref, mask, i, order, role):
    neighbors = [j for j in (i-1, i+1) if 0 <= j < len(rows) and mask[j]]
    covered = sum(any(abs(z.hz-ref[j, role]) <= 100 for z in rows[j][order] or ())
                  for j in neighbors)
    return dict(neighbors=len(neighbors), covered=covered)
