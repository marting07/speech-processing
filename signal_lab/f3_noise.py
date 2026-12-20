"""4.8.10: new noise blocks and read-only F3 recurrence diagnostics."""
import numpy as np

from .controlled_speech import LENGTH, ONSET
from .consensus_margins import contrast
from .formant_bottlenecks import score, supply
from .formant_energy import GRID, db
from .sources import _noise

CONFIGS = range(97, 145)
DRAWS = range(1, 21)
STAGES = ("local", "dp", "final")


def noise_seed(config, draw):
    if config not in CONFIGS or draw not in DRAWS:
        raise ValueError("Outside the registered noise panel")
    block = len(CONFIGS)*(draw-1)+config-CONFIGS.start
    modulus = 2147483647
    return 4810001*pow(16807, 4096*block, modulus) % modulus


def mix(clean, seed):
    """Keep the original dry waveform and calibrate only the added noise."""
    if clean.shape != (LENGTH,) or not np.isfinite(clean).all():
        raise ValueError("Invalid dry signal")
    power = np.mean(clean[ONSET:]**2)
    if power <= 0:
        raise ValueError("Silent source")
    noise = _noise(LENGTH, seed)
    noise -= noise.mean()
    noise *= np.sqrt(power/np.mean(noise[ONSET:]**2))*10**(-10/20)
    audio = clean+noise
    snr = db(power, np.mean((audio[ONSET:]-clean[ONSET:])**2))
    # Floating-point analysis only: never clip or rescale peaks above PCM full scale.
    if not np.isfinite(audio).all() or not np.isfinite(snr) or abs(snr-10) > 1e-8:
        raise ArithmeticError("Non-finite mixture or SNR outside protocol")
    audio.flags.writeable = False
    return audio


def contrast_delta(spectrum, correct, incorrect):
    power = abs(spectrum)**2

    def at(hz):
        d = abs(GRID-hz)
        return db(power[d <= 100].mean(), power[d <= 500].mean())

    return float(at(correct)-at(incorrect))


def reversal(dry, noisy):
    return int(dry > 0 and noisy < 0)


def anchor_fields(anchor, clean, mixture, wrong, selected):
    """Evaluate the original comparison even when neither pole survived."""
    if anchor is None:
        return dict(origin="other", original_flip="", fixed_flip="", near="")
    c, w = float(anchor["c_hz"]), float(anchor["i_hz"])
    dry = contrast_delta(clean, c, w)
    if abs(dry-(float(anchor["c_clean_contrast"])-float(anchor["i_clean_contrast"]))) > 1e-8:
        raise ArithmeticError("Original clean spectrum mismatch")
    original = float(anchor["c_contrast_db"])-float(anchor["i_contrast_db"])
    return dict(origin=anchor["group"], original_flip=reversal(dry, original),
                fixed_flip=reversal(dry, contrast_delta(mixture, c, w)),
                near=int(wrong and abs(selected-w) <= 100))


def measure(data, ref, i, path, anchor):
    _, traces, evidence, picks, ranks, _, clean, mixture = data
    values = picks[path][i]
    bank = supply(evidence[i], ref)
    result = score(bank, values, ref)
    row = dict(detected=int(bank.detected), available=int(bank.feasible["F3"]),
               viable=int(bank.feasible["joint"]))
    for stage in STAGES:
        row[stage+"_f3"] = result["F3"][stage]
        row[stage+"_joint"] = result["joint"][stage]
    wrong = row["detected"]-row["local_f3"]
    case = wrong*row["viable"]
    selected = float(values[0, 2]) if bank.detected else ""
    row.update(wrong=wrong, case=case, selected_hz=selected,
               **anchor_fields(anchor, clean[i], mixture[i], wrong, selected))
    if not case:
        return dict(row, correct_hz="", reassigned="", flip="", f3_gap="")
    ranking, trace = ranks[i][path], traces[path]
    pair = contrast(ranking, ref, trace.path[i], trace.final[i])
    if pair.hit or pair.incorrect != ranking.local:
        raise ArithmeticError("Incorrect frozen winner")
    a, b = pair.correct, pair.incorrect
    c, w = ranking.frame.triples[[a, b]]
    hz = float(ranking.frame.hz[c[2]])
    dry = contrast_delta(clean[i], hz, selected)
    noisy = contrast_delta(mixture[i], hz, selected)
    gap = float((ranking.values[a, 2]-ranking.values[b, 2]).sum())
    return dict(row, correct_hz=hz, reassigned=int(w[2] == c[1]),
                flip=reversal(dry, noisy), f3_gap=gap)
