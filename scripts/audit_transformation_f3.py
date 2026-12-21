"""7.1.1: audit F3 under noise without changing PSOLA, tracking or 7.1."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path

import numpy as np

from scripts import benchmark_transformation as prior
from signal_lab import psola, transformation_f3 as audit, voice_transform
from signal_lab.controlled_speech import SNR, STEADY, conditions, stimuli

DOCS = prior.ROOT/"docs"
PROTOCOL = "c3beebc436cf38e71404715d0ba00ddb070d64911e4ee053f13f673482cfef03"
CONTROLS = "667ef6d838a0f5e5eca23373c65c9834c2a102543b540f9cbfc8c72b2c298ebc"
SCALES = (1., audit.SCALE, 1.1)
TABLES = ("transformation_f3_711.csv", "transformation_poles_711.csv", "transformation_pairs_711.csv")
fmt = prior.control.fmt


def verify():
    prior.verify()
    manifest = DOCS/"transformation_f3_controls_711.sha256"
    if (prior.digest(manifest) != CONTROLS
            or prior.digest(DOCS/"transformation_f3_protocol_711.md") != PROTOCOL):
        raise ValueError("Changed 7.1.1 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(prior.ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def evaluate(group):
    condition = group[0][0]
    centers = condition.parameters(STEADY)[0]
    rows, pairs = {}, {}
    for (design, snr, x), expected in zip(group, SNR, strict=True):
        if design != condition or snr != expected:
            raise ValueError("Unpaired synthetic design")
        base = psola.transform(x)
        for f in SCALES:
            result = voice_transform.transform(x, formants=f)
            prior.check(x, result, base, (1., 1., f))
            observed, counts, poles = audit.inspect(result.samples, f*centers)
            if f == 1:
                reference = observed[0]
            if f == audit.SCALE:
                runs = audit.plan(x)
                replay = audit.Replay(x, runs, result.samples, observed,
                                      audit.check_plan(x, runs, result))
                if snr is None:
                    clean = replay
                else:
                    pairs[snr] = audit.paired(clean, replay, f*centers[2])
            rows[snr, f] = (observed[0], reference, f*centers[2], counts, poles)
    return condition, rows, pairs


def summarize(key, cases):
    hz, base, goal, counts, poles = zip(*cases)
    observed, baseline, target = map(np.asarray, (hz, base, goal))
    valid = np.isfinite(observed) & np.isfinite(baseline)
    error = abs(observed-target)
    control = abs(baseline-target)
    shift = observed-baseline
    row = dict(key, pairs=int(valid.sum()), signal_hits=int((error <= 100).sum()))
    for name, values in (("error", error), ("baseline", control), ("shift", shift)):
        row[name+"_f3_hz"] = fmt(np.median(values[valid])) if valid.any() else ""
    f = key["formants"]
    row["direction_f3"] = int((shift*(f-1) > 0).sum()) if f != 1 else ""
    row["improved_f3"] = int((error < control).sum()) if f != 1 else ""
    for name in ("stable", "admitted", "viable", "local", "dp", "hit", "missing", "wrong_high",
                 "dp_gain", "dp_drop", "smooth_gain", *audit.REASONS):
        row[name] = sum(c[name] for c in counts)
    geometry = []
    for order in audit.ORDERS:
        near = [z for bank in poles for z in bank[order]]
        geometry.append(dict(key, order=order, stable=len(near), admitted=sum(z[0] for z in near),
                             median_bw_hz=fmt(np.median([z[1] for z in near])) if near else "",
                             median_radius=fmt(np.median([z[2] for z in near])) if near else ""))
    return row, geometry


def summarize_pairs(key, cases):
    counts, spectra, errors, linearity = zip(*cases)
    row = dict(key, max_replay=fmt(max(errors)), max_linearity=fmt(max(linearity)))
    for name in counts[0]:
        row[name] = sum(c[name] for c in counts)
    for name in spectra[0]:
        row[name] = fmt(np.median([s[name] for s in spectra]))
    return row


def check_replay(rows):
    def key(r):
        return r["panel"], float(r["formants"]), r["vowel"]

    with (DOCS/"transformation_71.csv").open(newline="") as stream:
        expected = {key(r): r for r in csv.DictReader(stream)
                    if float(r["pitch"]) == float(r["duration"]) == 1}
    if len(rows) != 54 or len(expected) != 54 or set(map(key, rows)) != expected.keys():
        raise ValueError("Incomplete 7.1 F3 replay")
    for row in rows:
        original = expected[key(row)]
        for name in ("signals", "pairs", "direction_f3", "improved_f3",
                     "error_f3_hz", "baseline_f3_hz", "shift_f3_hz"):
            actual, value = str(row[name]), original[name]
            if actual != value and not (name.endswith("_hz") and actual and value
                                        and abs(float(actual)-float(value)) <= 1e-8):
                raise ArithmeticError(f"Changed 7.1 F3 aggregate: {key(row)} {name}")


def tables(results):
    groups, pairs = defaultdict(list), defaultdict(list)
    for (design, rows, comparisons), expected in zip(results, conditions(), strict=True):
        if design != expected:
            raise ValueError("Unexpected stimulus order")
        for v in ("all", design.vowel):
            for (snr, f), row in rows.items():
                groups[snr, f, v].append(row)
            for snr, comparison in comparisons.items():
                pairs[snr, v].append(comparison)
    main, poles, paired = [], [], []
    for snr, f, vowel in product(SNR, SCALES, ("all", *"aeiou")):
        n = 240 if vowel == "all" else 48
        cases = groups[snr, f, vowel]
        if len(cases) != n:
            raise ValueError("Incomplete panel")
        key = dict(panel="clean" if snr is None else f"{snr}dB", formants=f, vowel=vowel,
                   signals=n, frames=14*n)
        row, geometry = summarize(key, cases)
        main.append(row)
        poles.extend(geometry)
        if f == audit.SCALE and snr is not None:
            if len(pairs[snr, vowel]) != n:
                raise ValueError("Incomplete pairs")
            paired.append(summarize_pairs(key, pairs[snr, vowel]))
    check_replay(main)
    return main, poles, paired


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    stream = iter(stimuli())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = tables(pool.map(evaluate, zip(stream, stream, stream, strict=True), chunksize=2))
    verify()
    output.mkdir(mode=0o700)
    for name, rows in zip(TABLES, results, strict=True):
        prior.write_csv(output/name, rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
