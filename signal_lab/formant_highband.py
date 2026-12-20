"""4.7.4: paired high-band noise intervention and frozen pole measurements."""
from itertools import product

import numpy as np

from .formant_energy import GRID, measure, spectra
from .formant_motion import anchor, motion
from .transforms import fft, ifft
from .vocal_tract import FS

LOW = (20, 10)
HIGH = (20, 15, 10)
CELLS = tuple(product(LOW, HIGH))
GEOMETRY = ("delta_hz", "abs_hz", "delta_deg", "delta_r", "delta_bw")


def mixtures(dry, medium, noisy):
    """Scale only the additive noise, preserving conjugate symmetry and phase."""
    if (dry.ndim != 1 or dry.shape != medium.shape or dry.shape != noisy.shape
            or not all(np.isfinite(x).all() for x in (dry, medium, noisy))):
        raise ValueError("Expected three finite paired waves")
    n = len(dry)
    k = np.arange(n)
    high = np.minimum(k, n-k)*FS >= 2000*n
    original = fft(medium-dry)
    low_noise, high_noise = ifft(np.stack((original*~high, original*high)))
    if max(abs(low_noise.imag).max(), abs(high_noise.imag).max()) > 1e-11:
        raise ArithmeticError("Broken conjugate symmetry")
    for lo, hi in CELLS:
        a, b = 10**((20-lo)/20), 10**((20-hi)/20)
        wave = dry+a*low_noise.real+b*high_noise.real
        if lo == hi:
            endpoint = medium if lo == 20 else noisy
            if not np.allclose(wave, endpoint, atol=1e-11, rtol=0):
                raise ValueError("Mismatched control wave")
            wave = endpoint.view()
        if not np.isfinite(wave).all() or abs(wave).max() > 1:
            raise ArithmeticError("Invalid or clipped mixture")
        if not np.allclose(fft(wave-dry), original*np.where(high, b, a),
                           atol=1e-9, rtol=1e-10):
            raise ArithmeticError("Noise outside intended frequency mask")
        wave.flags.writeable = False
        yield (lo, hi), wave


def observe(dry_fft, audio, fit, bank, clean, ref, indices):
    """One row per frame and role; do not condition detection on a pole match."""
    mixed = spectra(audio)
    bands = measure(dry_fft, mixed, ref, indices, fit.magnitude)
    bins = abs(GRID-ref[indices, 1, None]) <= 100
    local_noise = (mixed[1, indices]-dry_fft[1, indices])*bins
    if not np.all(bins.any(axis=1)):
        raise ValueError("Empty F2 band")
    rows = []
    for j, i in enumerate(indices):
        common = dict(raw_f2=bands["F2"]["raw_snr"][j], pre_f2=bands["F2"]["pre_snr"][j],
                      raw_high=bands["high"]["raw_snr"][j], pre_high=bands["high"]["pre_snr"][j],
                      noise=local_noise[j], detected=bool(np.isfinite(fit.smoothed[i]).all()))
        roles = {}
        for k, role in ((1, "F2"), (2, "F3")):
            target = ref[i, k]
            src = anchor(clean[i][12], target)
            if src is None:
                raise ValueError("Unanticipated missing clean /u/ anchor")
            candidate = anchor(bank[i][12], target) is not None
            hit = bool(abs(fit.smoothed[i, k]-target) <= 100)
            m = motion(clean[i][12], bank[i][12], src)
            geometry = {key: m[key] for key in GEOMETRY} if m["pairs"] else {}
            roles[role] = dict(**common, candidate=candidate, hit=hit, **geometry)
        rows.append(roles)
    return rows


def contrast(before, after, config):
    """Differences are after minus before; do not impute unmatched poles."""
    out = dict(config=config)
    for name in ("candidate", "hit"):
        out[name+"_loss"] = int(before[name] and not after[name])
        out[name+"_gain"] = int(after[name] and not before[name])
    for key in ("pre_f2", "raw_f2", "pre_high", "raw_high"):
        out[key] = after[key]-before[key]
    base = before["noise"]
    diff = after["noise"]-base
    out["relative"] = float(np.sqrt(np.vdot(diff, diff).real/np.vdot(base, base).real))
    if "delta_hz" in before and "delta_hz" in after:
        for key in GEOMETRY:
            out[key] = after[key]-before[key]
    return out
