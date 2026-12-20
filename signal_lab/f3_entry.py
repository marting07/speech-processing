"""4.8.13: identical additive noise, only the vowel entry envelope differs."""
import numpy as np

from .controlled_speech import LENGTH, ONSET, STEADY
from .f3_noise import mix
from .f3_pairs import MOVEMENT, compare
from .formant_energy import GRID, db, power
from .sources import _noise

LEVELS = ("weak", "zero")
SNR_FIELDS = ("global_db", "local_db", "pre_db", "band_db")


def attenuate(zero):
    if zero.shape != (LENGTH,) or not np.isfinite(zero).all():
        raise ValueError("Invalid reference signal")
    weak = zero.copy()
    phase = np.arange(STEADY-ONSET)/(STEADY-ONSET)
    weak[ONSET:STEADY] *= 10**(-12*(1-phase)/20)
    weak.flags.writeable = False
    return weak


def paired_mix(zero, seed):
    """Reproduce the frozen zero-level calibration once, without rescaling weak."""
    weak = attenuate(zero)
    noise = _noise(LENGTH, seed)
    noise -= noise.mean()
    power0 = np.mean(zero[ONSET:]**2)
    if power0 <= 0:
        raise ValueError("Silent reference")
    noise *= np.sqrt(power0/np.mean(noise[ONSET:]**2))*10**(-10/20)
    noise.flags.writeable = False
    waves = {"weak": weak+noise, "zero": zero+noise}
    if not np.array_equal(waves["zero"], mix(zero, seed)):
        raise ArithmeticError("Reference mixture differs from 4.8.10")
    for region in (slice(ONSET), slice(STEADY, None)):
        if not np.array_equal(waves["weak"][region], waves["zero"][region]):
            raise ArithmeticError("Audio changed outside the transition")
    for name, dry in zip(LEVELS, (weak, zero), strict=True):
        waves[name].flags.writeable = False
        if not np.allclose(waves[name]-dry, noise, atol=1e-14, rtol=0):
            raise ArithmeticError("Different additive samples")
    return waves, noise


def global_snr(dry, noise):
    return float(db(np.mean(dry[ONSET:]**2), np.mean(noise[ONSET:]**2)))


def local_snr(signal_spectrum, noise_spectrum, target):
    """Separate clean/noise spectra, both before and after pre-emphasis."""
    band = abs(GRID-target) <= 180
    signal, noise = power(signal_spectrum), power(noise_spectrum)
    raw, pre = db(signal.sum(axis=1), noise.sum(axis=1))
    return dict(local_db=float(raw), pre_db=float(pre),
                band_db=float(db(signal[1, band].sum(), noise[1, band].sum())))


def geometry(clean, noisy, i, order, target):
    if not (clean.periodic[i] and noisy.periodic[i]):
        reason = "gate"
    elif clean.pairs[i][order] is None or noisy.pairs[i][order] is None:
        reason = "unresolved"
    else:
        return compare(clean, noisy, i, order, target)
    return dict(match=reason, agree=0, **dict.fromkeys(MOVEMENT, ""))


def paired_motion(weak, zero):
    both = all(item["match"] == "paired" for item in (weak, zero))
    result = dict(both=int(both), agree_both=int(weak["agree"] and zero["agree"]))
    for prefix, item in zip(LEVELS, (weak, zero), strict=True):
        for key in ("match", "agree", *MOVEMENT):
            result[prefix+"_"+key] = item[key]
        result[prefix+"_abs_r"] = abs(item["delta_r"]) if item["match"] == "paired" else ""
    return result


def decisions(records):
    """Evaluate each path on the same supply, counting gaps as non-hits."""
    row = {k: records["4.5"][k] for k in ("detected", "available", "viable")}
    for path, prefix in (("4.5", "base"), ("D", "d")):
        item = records[path]
        if any(item[k] != row[k] for k in ("detected", "available", "viable")):
            raise ArithmeticError("Mismatched method supply")
        local, final = item["local_f3"], item["final_f3"]
        for k in ("local_f3", "dp_f3", "final_f3", "final_joint"):
            row[prefix+"_"+k] = item[k]
        row[prefix+"_recovered"] = int(not local and final)
        row[prefix+"_lost"] = int(local and not final)
        row[prefix+"_without"] = int(not row["available"] and final)
    return row
