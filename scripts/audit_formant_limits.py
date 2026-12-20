"""Post hoc 4.8.6 diagnostic: separate frequency and bandwidth exclusions."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_formant_bottlenecks import prior, verify
from signal_lab.formant_bottlenecks import available
from signal_lab.pole_models import FS, ORDERS, fit_bank, prepare


def split_limits(hz, width, ref):
    freq = (hz >= 100) & (hz <= 3750)
    masks = dict(stable=np.ones(len(hz), bool), frequency=freq,
                 min_only=freq & (width >= 10), max_only=freq & (width <= 600),
                 in_range=freq & (width >= 10) & (width <= 600))
    result = {}
    for name, mask in masks.items():
        possible, missing = available(hz[mask], ref)
        result[name] = int(possible["joint"])
        result["missing_"+name] = missing
    return result


def run(source, output):
    if output.exists():
        raise FileExistsError("Choose a new output file")
    verify()
    with source.open(newline="") as stream:
        expected = {(int(r["config"]), int(r["frame"])): r
                    for r in csv.DictReader(stream) if r["path"] == "4.5"}
    rows = []
    for j, (condition, level, audio) in enumerate(prior.stimuli()):
        if condition.vowel != "i" or level != 10:
            continue
        panel = prepare(audio, FS)
        bank = fit_bank(panel, "Burg")
        ref = condition.reference(panel.times)
        for i in np.flatnonzero(prior.masks(panel.times)["transition"]):
            config = j//len(prior.SNR)+1
            old = expected.pop((config, i))
            if not panel.periodic[i]:
                raise ArithmeticError("Unexpected nonperiodic focus frame")
            roots = np.concatenate([bank.roots[p][i] for p in ORDERS])
            roots = roots[(roots.imag > 1e-7) & (abs(roots) < 1)]
            row = split_limits(FS*np.angle(roots)/(2*np.pi), -FS*np.log(abs(roots))/np.pi, ref[i])
            if any(old[k] != str(row[k]) for k in ("stable", "missing_stable", "in_range")):
                raise ArithmeticError("Focus availability mismatch")
            rows.append(dict(config=config, frame=i, **row))
    if expected or len(rows) != 288:
        raise ArithmeticError("Incomplete focus")
    prior.write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
