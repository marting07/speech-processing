"""5.1 / 5.2: measure complete signals and publish only group summaries."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_formant_closure as closure
from signal_lab.controlled_speech import SNR, conditions, stimuli
from signal_lab.lpc_synthesis import analyze, measure, quantize, reconstruct


def check(wave):
    packet = analyze(wave, 8000)
    m = measure(wave, packet, reconstruct(packet))
    accurate = (m.peak_error <= 1e-8 and m.boundary_error <= 1e-8 and m.max_reflection < 1
                and (m.reconstruction_db >= 140 if np.any(wave) else m.peak_error == 0))
    reduced = quantize(packet)
    q = measure(wave, reduced, reconstruct(reduced))
    return m, q.reconstruction_db, accurate


def recordings():
    cases, signature = closure.human.panel()
    if (len(cases) != 100 or
            json.loads((closure.PANEL/"freeze.json").read_text())["panel"] != signature):
        raise ValueError("Changed development panel")
    for _, word, samples in cases:
        yield closure.human.WORDS[word], samples


def summarize(label, groups, expected):
    if set(groups) != set("aeiou") or any(len(g) != expected for g in groups.values()):
        raise ValueError("Unexpected panel composition")
    for vowel in ("all", *"aeiou"):
        group = (sum(groups.values(), []) if vowel == "all" else groups[vowel])
        metrics, reduced, passed = zip(*group)
        ratios = [m.reconstruction_db for m in metrics if m.reconstruction_db is not None]
        gains = [m.prediction_db for m in metrics if m.prediction_db is not None]
        control = [db for db in reduced if db is not None]
        yield dict(panel=label, vowel=vowel, signals=len(group), passed=sum(passed),
                   nonsilent=len(ratios), max_abs=max(m.peak_error for m in metrics),
                   max_jump_error=max(m.boundary_error for m in metrics),
                   max_rms=max(m.rms_error for m in metrics),
                   max_reflection=max(m.max_reflection for m in metrics),
                   min_ser_db=min(ratios, default=None),
                   median_gain_db=float(np.median(gains)) if gains else None,
                   median_q16_ser_db=float(np.median(control)) if control else None)


def run(output, include_dev=False):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    closure.verify()
    panels = {snr: defaultdict(list) for snr in SNR}
    for (c, snr, wave), expected in zip(stimuli(), product(conditions(), SNR), strict=True):
        if expected != (c, snr):
            raise ValueError("Changed 4.7 panel")
        panels[snr][c.vowel].append(check(wave))
    rows = []
    for snr, groups in panels.items():
        rows.extend(summarize("clean" if snr is None else f"{snr}dB", groups, 48))
    if include_dev:
        dev = defaultdict(list)
        for vowel, wave in recordings():
            dev[vowel].append(check(wave))
        rows.extend(summarize("dev", dev, 20))
    closure.verify()
    output.mkdir(mode=0o700)
    closure.human.write_csv(output/"lpc_synthesis_52.csv", rows)
    for row in rows:
        if row["vowel"] == "all":
            print(row)
    if any(r["signals"] != r["passed"] for r in rows):
        raise ArithmeticError("Failed per-signal reconstruction criteria")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-dev", action="store_true", help="Requires sealed local 4.6.2 panel")
    run(**vars(parser.parse_args()))
