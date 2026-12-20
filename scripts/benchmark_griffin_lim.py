"""5.6: check convergence and compare synthetic signals against frozen 5.5."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from scripts import benchmark_cepstral as prior
from scripts.benchmark_vocoder import yin
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import cepstral, griffin_lim as gl, lpc_synthesis
from signal_lab.controlled_speech import FS, ONSET, SNR, conditions, stimuli

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "ad938138430379a78ef7144c00846c21c0cbd8cbc642d84c9869922ad157386b"
CONTROLS = "1264d6540aabb9660daa62e6d1363d67eb6035de57dbf21b8c8351026aa3001b"
ROUTES = (*prior.ROUTES, *(f"GL{i}" for i in gl.STEPS))


def verify():
    prior.verify()
    manifest = ROOT/"docs/griffin_lim_controls_56.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/griffin_lim_protocol_56.md") != PROTOCOL:
        raise ValueError("Changed 5.6 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def check_curve(errors):
    if (errors.shape != (33,) or not np.isfinite(errors).all()
            or np.any(errors < 0) or np.any(np.diff(errors) > 1e-10)
            or errors[-1] >= errors[0]):
        raise ArithmeticError("Failed magnitude convergence")


def evaluate(case):
    condition, snr, x = case
    target = gl.magnitude(x)
    recovery = gl.recover(target, len(x))
    check_curve(recovery.errors)
    reference = cepstral.compare(x)
    bank = lpc_synthesis.analyze(x, FS)
    outputs = (reference.lpc, reference.control, reference.synthetic,
               *(recovery.snapshots[i] for i in gl.STEPS))
    rows = {}
    for name, y in zip(ROUTES, outputs, strict=True):
        if x.shape != y.shape or not np.isfinite(y).all():
            raise ArithmeticError(f"Invalid {name} waveform")
        m = lpc_synthesis.measure(x, bank, y)
        if name in ("LPC52", "full_phase") and not (
                m.max_reflection < 1 and m.peak_error <= 1e-8 and m.boundary_error <= 1e-8
                and m.reconstruction_db >= 140):
            raise ArithmeticError(f"Changed {name} control")
        centers, hz = yin(y, ONSET, slice(None))
        goal = condition.pitch * (1.05 - .1*centers*FS/(len(x)-ONSET))
        error = gl.relative_error(target, gl.magnitude(y))
        if name.startswith("GL") and error != recovery.errors[int(name[2:])]:
            raise ArithmeticError(f"Wrong snapshot: {name}")
        rows[name] = dict(error=error, rms=m.rms_error, jump=m.boundary_error,
                          over=int(np.max(abs(y)) > 1),
                          hits=int(np.count_nonzero(abs(hz-goal) <= .05*goal)), windows=len(goal))
    return condition, snr, rows


def summarize(groups):
    for snr, name in product(SNR, ROUTES):
        panel = "clean" if snr is None else f"{snr}dB"
        for vowel in ("all", *"aeiou"):
            cases = [row for v in ("aeiou" if vowel == "all" else vowel)
                     for row in groups[snr, name, v]]
            if len(cases) != (240 if vowel == "all" else 48):
                raise ValueError("Wrong 4.7 panel composition")
            row = dict(panel=panel, method=name, vowel=vowel, signals=len(cases))
            for field, key, op in (("median_error", "error", np.median), ("max_error", "error", max),
                                   ("rms", "rms", np.median), ("jump", "jump", max)):
                row[field] = format(op([case[key] for case in cases]), ".10g")
            for key in ("over", "hits", "windows"):
                row[key] = sum(case[key] for case in cases)
            yield row


def reconcile(rows):
    def counts(row):
        return tuple(str(row[k]) for k in ("panel", "method", "vowel", "signals",
                                            "over", "hits", "windows"))

    with (ROOT/"docs/cepstral_55.csv").open(newline="") as stream:
        expected = [counts(row) for row in csv.DictReader(stream)]
    if [counts(row) for row in rows if row["method"] in prior.ROUTES] != expected:
        raise ArithmeticError("5.5 reference counts differ")


def run(output, workers=1):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = pool.map(evaluate, stimuli(), chunksize=4)
        for (condition, snr, rows), expected in zip(cases, product(conditions(), SNR), strict=True):
            if (condition, snr) != expected:
                raise ValueError("Unexpected 4.7 condition")
            for name, row in rows.items():
                groups[snr, name, condition.vowel].append(row)
    results = list(summarize(groups))
    reconcile(results)
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"griffin_lim_56.csv", results)
    print("720 convergence checks passed; all 5.5 reference counts match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
