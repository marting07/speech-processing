"""6.2: compare Wiener and frozen 6.1 controls on the same synthetic pairs."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import benchmark_enhancement as prior
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import enhancement_panel as panel, spectral_subtraction as ss, wiener
from signal_lab.controlled_speech import conditions

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "b304e2c40d2f531539081ef82ec12352271b6e8d440b8d308f2390e4a8aed610"
CONTROLS = "db7c8e99c8fb4f1d1b6a0b63dedfe18da3228c112b066f99c09ab58e279e7e6c"
REFERENCES = ("magnitude", "power")


def verify():
    prior.verify()
    manifest = ROOT/"docs/wiener_controls_62.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/wiener_protocol_62.md") != PROTOCOL:
        raise ValueError("Changed 6.2 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def check_replay(rows):
    with (ROOT/"docs/enhancement_61.csv").open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    if len(expected) != 126 or len(rows) != len(expected):
        raise ValueError("Incomplete 6.1 replay")
    for row, original in zip(rows, expected, strict=True):
        for key, value in original.items():
            actual = "" if row[key] is None else str(row[key])
            if actual == value:
                continue
            if (actual and value and key.startswith(("max_", "median_", "p10_"))
                    and abs(float(actual)-float(value)) <= 1e-8):
                continue
            raise ArithmeticError(f"Changed 6.1 aggregate: {key}")


def measure(pair, level):
    result = wiener.enhance(pair.mixture, pair.calibration)
    clean = pair.clean
    noise = pair.mixture-clean
    voice = ss.apply_gain(clean, result.gain)
    residual = ss.apply_gain(noise, result.gain)
    y = result.samples
    if any(a.shape != clean.shape or not np.isfinite(a).all() for a in (y, voice, residual)):
        raise ArithmeticError("Invalid Wiener output")
    error = np.max(abs(y-(voice+residual)))
    if error > 1e-8 or (level is None and np.max(abs(y-clean)) > 1e-8):
        raise ArithmeticError("Invalid Wiener decomposition or identity")
    row = dict(additive=error, over=int(np.max(abs(y)) > 1),
               distortion=100*np.sqrt(prior.energy(voice-clean)/prior.energy(clean)))
    if level is None:
        row["identity"] = np.max(abs(y-clean))
    else:
        row.update(delta=prior.db_ratio(noise, y-clean), attenuation=prior.db_ratio(noise, residual))
    return row


def evaluate(indexed):
    index, condition = indexed
    rows = {}
    for (kind, level), pair in panel.panel(index, condition).items():
        for method in prior.METHODS:
            rows[kind, level, method] = prior.measure(pair, level, method)
        candidate = measure(pair, level)
        if level is not None:
            for name in REFERENCES:
                control = rows[kind, level, name]
                candidate[name] = (candidate["delta"]-control["delta"],
                                   candidate["distortion"]-control["distortion"])
        rows[kind, level, "wiener"] = candidate
    return condition, rows


def paired(cases, method):
    delta, distortion = np.array([c[method] for c in cases]).T
    return dict(median_advantage_db=prior.fmt(np.median(delta)),
                wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                losses=int((delta < 0).sum()),
                median_voice_diff_pp=prior.fmt(np.median(distortion)))


def summarize(groups):
    for kind, level in panel.PANELS:
        for vowel in ("all", *"aeiou"):
            cases = [r for v in ("aeiou" if vowel == "all" else vowel)
                     for r in groups[kind, level, "wiener", v]]
            if len(cases) != (240 if vowel == "all" else 48):
                raise ValueError("Wrong Wiener panel composition")
            row = dict(noise=kind, snr_db=level, vowel=vowel, signals=len(cases),
                       over=sum(r["over"] for r in cases),
                       max_additive=prior.fmt(max(r["additive"] for r in cases)),
                       median_voice_error_pct=prior.fmt(np.median([r["distortion"] for r in cases])),
                       max_identity="", median_delta_db="", p10_delta_db="", improved="",
                       tied="", worse="", median_noise_reduction_db="", goal_met="")
            if level is None:
                row["max_identity"] = prior.fmt(max(r["identity"] for r in cases))
            else:
                delta = np.array([r["delta"] for r in cases])
                row.update(median_delta_db=prior.fmt(np.median(delta)),
                           p10_delta_db=prior.fmt(np.percentile(delta, 10)),
                           improved=int((delta > 0).sum()), tied=int((delta == 0).sum()),
                           worse=int((delta < 0).sum()),
                           median_noise_reduction_db=prior.fmt(np.median([r["attenuation"] for r in cases])))
                if vowel == "all":
                    row["goal_met"] = int(np.median(delta) > 0 and row["improved"] >= .75*len(cases))
            yield row, cases


def run(output, workers=1):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(evaluate, enumerate(conditions()), chunksize=4)
        for expected, (condition, values) in zip(conditions(), results, strict=True):
            if condition != expected:
                raise ValueError("Unexpected panel order")
            for key, row in values.items():
                groups[(*key, condition.vowel)].append(row)
    check_replay(list(prior.summarize(groups)))
    rows, comparisons = [], []
    for row, cases in summarize(groups):
        rows.append(row)
        if row["snr_db"] is not None:
            for method in REFERENCES:
                comparisons.append(dict(noise=row["noise"], snr_db=row["snr_db"],
                                        vowel=row["vowel"], signals=len(cases), reference=method,
                                        **paired(cases, method)))
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"wiener_62.csv", rows)
    write_csv(output/"wiener_pairs_62.csv", comparisons)
    goals = [r["goal_met"] for r in rows if r["goal_met"] != ""]
    print("6.1 replay matched. Wiener goals met:", sum(goals), "of", len(goals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
