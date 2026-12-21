"""7.1: paired measurements versus the frozen 5.7 pitch/duration control."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path

import numpy as np

from scripts import benchmark_psola as control, benchmark_recognition_67 as prior
from scripts.benchmark_vocoder import yin
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import psola, voice_transform
from signal_lab.controlled_speech import ONSET, STEADY, SNR, conditions, stimuli

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "7b91ecc5fee7489ccae635f39f720ca9491e2c325bb462afeeb1d52a88c363d6"
CONTROLS = "809db9bf3ce8eae67e89d0a3f62920392c624a293e11e05b0d10a3452f4a12e9"
ROUTES = tuple((p, d, 1.) for p, d in control.ROUTES) + (
    (1., 1., .9), (1., 1., 1.1), (.8, 1.25, .9), (1.25, .8, 1.1))


def verify():
    prior.verify()
    manifest = ROOT/"docs/transformation_controls_71.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/transformation_protocol_71.md") != PROTOCOL:
        raise ValueError("Changed 7.1 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def check_replay(rows):
    with (ROOT/"docs/psola_57.csv").open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    if len(expected) != 126 or len(rows) != len(expected):
        raise ValueError("Incomplete 5.7 replay")
    for row, original in zip(rows, expected, strict=True):
        for key, value in original.items():
            actual = str(row[key])
            if actual == value:
                continue
            if (actual and value and key.startswith(("median_", "max_", "shift_", "identity", "control"))
                    and abs(float(actual)-float(value)) <= 1e-8):
                continue
            raise ArithmeticError(f"Changed 5.7 aggregate: {key}")


def check(x, result, baseline, route):
    p, d, f = route
    y = result.samples
    if y.shape != (round(len(x)*d),) or not np.isfinite(y).all():
        raise ArithmeticError("Unexpected length or nonfinite output")
    for name in ("analysis", "synthesis", "sources"):
        if not np.array_equal(getattr(result, name), getattr(baseline, name)):
            raise ArithmeticError("Changed epoch calendar")
    if f == 1 and not np.max(abs(y-baseline.samples)) <= 1e-8:
        raise ArithmeticError("Failed PSOLA parity")
    if p == d == f == 1 and not np.max(abs(y-x)) <= 1e-8:
        raise ArithmeticError("Failed identity")


def evaluate(case):
    condition, snr, x = case
    original = control.formants(x, 1.)
    centers, _ = condition.parameters(STEADY)
    references, rows = {}, {}
    for p, d, f in ROUTES:
        if f == 1:
            base = psola.transform(x, pitch=p, duration=d)
            control.check(x, base, d)
            references[p, d] = base, control.formants(base.samples, d)
        base, unshifted = references[p, d]
        result = voice_transform.transform(x, pitch=p, duration=d, formants=f)
        check(x, result, base, (p, d, f))
        y = result.samples
        onset = round(ONSET*d)
        times, hz = yin(y, onset, slice(None))
        _, early = yin(y[:onset], 0, slice(None))
        goal = condition.pitch*p*(1.05-.1*times/(.24*d))
        observed = control.formants(y, d)
        rows[p, d, f] = dict(hits=int((abs(hz-goal) <= .05*goal).sum()), windows=len(hz),
                             missing=int(np.isnan(hz).sum()), early_windows=len(early),
                             false_voiced=int(np.isfinite(early).sum()), over=int(max(abs(y)) > 1),
                             no_marks=int(len(result.synthesis) == 0),
                             peak=np.max(abs(y)), rms_db=10*np.log10(np.mean(y*y)/np.mean(x*x)),
                             error=abs(observed-f*centers), baseline=abs(unshifted-f*centers),
                             shift=observed-unshifted, deviation=abs(observed-f*original))
    return condition, snr, rows


def summarize(groups):
    for snr, (p, d, f) in product(SNR, ROUTES):
        for vowel in ("all", *"aeiou"):
            cases = [r for v in ("aeiou" if vowel == "all" else vowel)
                     for r in groups[snr, p, d, f, v]]
            n = len(cases)
            if n != (240 if vowel == "all" else 48):
                raise ValueError("Unexpected 4.7 panel")
            row = dict(panel="clean" if snr is None else f"{snr}dB", pitch=p, duration=d,
                       formants=f, vowel=vowel, signals=n)
            for key in ("hits", "windows", "missing", "early_windows", "false_voiced", "no_marks", "over"):
                row[key] = sum(r[key] for r in cases)
            row["max_peak"] = control.fmt(max(r["peak"] for r in cases))
            row["median_rms_db"] = control.fmt(np.median([r["rms_db"] for r in cases]))
            row["pitch_goal"] = (int(row["hits"] >= (.90 if snr is None else .75)*row["windows"])
                                 if vowel == "all" else "")
            names = ("error", "baseline", "shift", "deviation")
            valid = [r for r in cases if all(np.isfinite(r[k]).all() for k in names)]
            row["pairs"] = len(valid)
            for i in range(3):
                suffix = f"_f{i+1}"
                for key in names:
                    row[key+suffix+"_hz"] = (control.fmt(np.median([r[key][i] for r in valid]))
                                             if valid else "")
                direction = sum(int(r["shift"][i]*(f-1) > 0) for r in valid)
                improved = sum(int(r["error"][i] < r["baseline"][i]) for r in valid)
                row["direction"+suffix] = direction if f != 1 else ""
                row["improved"+suffix] = improved if f != 1 else ""
                tested = vowel == "all" and snr is None and f != 1
                row["goal"+suffix] = int(direction >= .75*n and improved > .5*n) if tested else ""
            yield row


def run(output, workers=1):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups, replay = defaultdict(list), defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fn, store in ((control.evaluate, replay), (evaluate, groups)):
            results = pool.map(fn, stimuli(), chunksize=3)
            for (condition, snr, rows), expected in zip(results, product(conditions(), SNR), strict=True):
                if (condition, snr) != expected:
                    raise ValueError("Unexpected stimulus order")
                for route, row in rows.items():
                    store[(snr, *route, condition.vowel)].append(row)
            if fn is control.evaluate:
                check_replay(list(control.summarize(replay)))
                print("5.7 replay matched.", flush=True)
    results = list(summarize(groups))
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"transformation_71.csv", results)
    for key in ("pitch_goal", "goal_f1", "goal_f2", "goal_f3"):
        goals = [r[key] for r in results if r[key] != ""]
        print(key, sum(goals), "of", len(goals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
