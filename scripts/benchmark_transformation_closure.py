"""7.2: paired waveform evaluation of 7.1 versus same-calendar PSOLA."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path

import numpy as np

from scripts import audit_transformation_f3, audit_transformation_margins
from scripts import benchmark_transformation as prior
from signal_lab import psola, transformation_closure as wave, voice_transform
from signal_lab.controlled_speech import ONSET, SNR, STEADY, conditions, stimuli

DOCS = prior.ROOT/"docs"
PROTOCOL = "05fdec30b116360cd279d05c2092ef6dc2f476a3de3cfe08c7b2420b6a7d2c2b"
CONTROLS = "06cb93193229f7ed654d4ff1a24b2a4e821533d4f6f3d0e02d7ab87c8efe48e1"
ROUTES = tuple(route for route in prior.ROUTES if route[2] != 1)
COUNTS = ("hits", "windows", "missing", "early_windows", "false_voiced", "over", "no_marks")
EPS = 1e-8
fmt = prior.control.fmt


def verify():
    audit_transformation_f3.verify()
    audit_transformation_margins.verify()
    manifest = DOCS/"transformation_closure_controls_72.sha256"
    if (prior.digest(manifest) != CONTROLS
            or prior.digest(DOCS/"transformation_closure_protocol_72.md") != PROTOCOL):
        raise ValueError("Changed 7.2 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(prior.ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def measure(result, pitch, duration, nominal):
    y = result.samples
    onset = round(ONSET*duration)
    times, hz = prior.yin(y, onset, slice(None))
    _, early = prior.yin(y[:onset], 0, slice(None))
    goal = nominal*pitch*(1.05-.1*times/(.24*duration))
    peak = max(abs(y))
    stats = dict(hits=int((abs(hz-goal) <= .05*goal).sum()), windows=len(hz),
                 missing=int(np.isnan(hz).sum()), early_windows=len(early),
                 false_voiced=int(np.isfinite(early).sum()), over=int(peak > 1),
                 no_marks=int(not len(result.synthesis)), peak=peak,
                 jump=wave.normalized_jump(y[onset:]))
    return stats, wave.shape(wave.envelope(y[round(STEADY*duration):]))


def evaluate(group):
    design = group[0][0]
    clean = wave.envelope(group[0][2][STEADY:])
    original = wave.shape(clean)
    rows = {}
    for (condition, snr, x), expected in zip(group, SNR, strict=True):
        if (condition, snr) != (design, expected):
            raise ValueError("Expected one clean/noisy triplet per design")
        controls = {}
        for p, d, f in ROUTES:
            if (p, d) not in controls:
                base = psola.transform(x, pitch=p, duration=d)
                prior.control.check(x, base, d)
                identity = voice_transform.transform(x, pitch=p, duration=d, formants=1.)
                prior.check(x, identity, base, (p, d, 1.))
                controls[p, d] = base, *measure(base, p, d, condition.pitch)
            base, control, unshifted = controls[p, d]
            out = voice_transform.transform(x, pitch=p, duration=d, formants=f)
            prior.check(x, out, base, (p, d, f))
            stats, observed = measure(out, p, d, condition.pitch)
            target = wave.shape(clean, f)
            rows[snr, p, d, f] = (control, stats, wave.distance(unshifted, target),
                                   wave.distance(observed, target), wave.distance(observed, original))
    return design, rows


def summarize(key, cases):
    ref, out, base_error, error, original = zip(*cases)
    row = dict(key, signals=len(cases))
    for prefix, stats in (("base_", ref), ("", out)):
        for k in COUNTS:
            row[prefix+k] = sum(s[k] for s in stats)
        row[prefix+"max_peak"] = fmt(max(s["peak"] for s in stats))
    jumps = np.array([y["jump"]-b["jump"] for b, y in zip(ref, out, strict=True)])
    gain = np.subtract(base_error, error)
    row.update(base_db=fmt(np.median(base_error)), error_db=fmt(np.median(error)),
               gain_db=fmt(np.median(gain)), wins=int((gain > EPS).sum()),
               losses=int((gain < -EPS).sum()), ties=int((abs(gain) <= EPS).sum()),
               nearer_target=int((np.subtract(original, error) > EPS).sum()),
               jump_delta=fmt(np.median(jumps)), jump_delta_p95=fmt(np.percentile(jumps, 95)))
    overall = key["vowel"] == "all"
    clean = key["panel"] == "clean"
    row["pitch_goal"] = int(row["hits"] >= (.90 if clean else .75)*row["windows"]) if overall else ""
    row["shape_goal"] = (int(min(row["wins"], row["nearer_target"]) > len(cases)/2)
                         if overall and clean else "")
    return row


def check_replay(rows):
    def key(r, scale):
        return r["panel"], float(r["pitch"]), float(r["duration"]), float(scale), r["vowel"]

    expected = set(product(("clean", "20dB", "10dB"), ROUTES, ("all", *"aeiou")))
    with (DOCS/"transformation_71.csv").open(newline="") as f:
        reference = {key(r, r["formants"]): r for r in csv.DictReader(f)}
    for row in rows:
        panel, p, d, f, v = key(row, row["formants"])
        expected.remove((panel, (p, d, f), v))
        for prefix, scale in (("base_", 1.), ("", f)):
            old = reference[key(row, scale)]
            if (int(row["signals"]) != int(old["signals"])
                    or any(int(row[prefix+k]) != int(old[k]) for k in COUNTS)
                    or not abs(float(row[prefix+"max_peak"])-float(old["max_peak"])) <= EPS):
                raise ArithmeticError("7.1 pitch or amplitude replay mismatch")
    if expected:
        raise ValueError("Incomplete 7.2 panel")


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups = defaultdict(list)
    stream = iter(stimuli())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(evaluate, zip(stream, stream, stream, strict=True), chunksize=2)
        for (design, cases), expected in zip(results, conditions(), strict=True):
            if design != expected:
                raise ValueError("Unexpected panel order")
            for k, case in cases.items():
                for v in ("all", design.vowel):
                    groups[*k, v].append(case)
    rows = []
    for snr, (p, d, f), v in product(SNR, ROUTES, ("all", *"aeiou")):
        key = dict(panel="clean" if snr is None else f"{snr}dB", pitch=p, duration=d,
                   formants=f, vowel=v)
        rows.append(summarize(key, groups[snr, p, d, f, v]))
    check_replay(rows)
    verify()
    output.mkdir(mode=0o700)
    prior.write_csv(output/"transformation_closure_72.csv", rows)
    totals = [r for r in rows if r["vowel"] == "all"]
    for k in ("pitch_goal", "shape_goal"):
        goals = [r[k] for r in totals if r[k] != ""]
        print(k, sum(goals), "of", len(goals))
    print("Peaks over 1:", sum(r["over"]+r["base_over"] for r in totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
