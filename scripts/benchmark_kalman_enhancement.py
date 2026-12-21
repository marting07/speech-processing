"""6.6: paired single-channel Kalman, Wiener and spectral subtraction audit."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import benchmark_enhancement as base, benchmark_rls, benchmark_wiener as prior
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import enhancement_panel as panel, kalman_enhancement as kalman
from signal_lab.controlled_speech import conditions

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "ccc626d22e972aff2123539a4d1185a238c2bd338297936ff37e47001d532901"
CONTROLS = "97738d6877da4bfe9479a3347cdae874dce30a08c3ff2104629cc149568a5746"
REFERENCES = (*prior.REFERENCES, "wiener")


def verify():
    benchmark_rls.verify()
    manifest = ROOT/"docs/kalman_controls_66.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/kalman_protocol_66.md") != PROTOCOL:
        raise ValueError("Changed 6.6 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def check_replay(name, rows, count):
    with (ROOT/"docs"/name).open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    if len(rows) != count or len(expected) != count:
        raise ValueError("Incomplete Wiener replay")
    for row, original in zip(rows, expected, strict=True):
        for key, value in original.items():
            actual = "" if row[key] is None else str(row[key])
            if actual == value:
                continue
            if (actual and value and key.startswith(("median_", "p10_", "max_"))
                    and abs(float(actual)-float(value)) <= 1e-8):
                continue
            raise ArithmeticError(f"Changed {name} aggregate: {key}")


def measure(pair, level):
    result = kalman.enhance(pair.mixture, pair.calibration)
    y, clean = result.samples, pair.clean
    noise = pair.mixture-clean
    voice = kalman.replay(clean, result.gain)
    residual = kalman.replay(noise, result.gain)
    if any(a.shape != clean.shape or not np.isfinite(a).all() for a in (y, voice, residual)):
        raise ArithmeticError("Invalid Kalman response")
    additive = np.max(abs(y-(voice+residual)))
    if additive > 1e-8 or (level is None and np.max(abs(y-clean)) > 1e-8):
        raise ArithmeticError("Failed Kalman identity or decomposition")
    row = dict(additive=additive, over=int(np.max(abs(y)) > 1),
               distortion=100*np.sqrt(base.energy(voice-clean)/base.energy(clean)),
               covariance=result.max_covariance_error)
    if level is None:
        row["identity"] = np.max(abs(y-clean))
    else:
        row.update(delta=base.db_ratio(noise, y-clean), attenuation=base.db_ratio(noise, residual))
    return row


def evaluate(indexed):
    index, condition = indexed
    rows = {}
    for (kind, level), pair in panel.panel(index, condition).items():
        for name in base.METHODS:
            rows[kind, level, name] = base.measure(pair, level, name)
        for name, scorer, references in (("wiener", prior.measure, prior.REFERENCES),
                                          ("kalman", measure, REFERENCES)):
            result = scorer(pair, level)
            if level is not None:
                for key in references:
                    ref = rows[kind, level, key]
                    result[key] = (result["delta"]-ref["delta"],
                                   result["distortion"]-ref["distortion"])
            rows[kind, level, name] = result
    return condition, rows


def tables(groups, method, references):
    # Adapt the method key to reuse the frozen 6.2 aggregation and thresholds.
    view = {(kind, level, "wiener", vowel): values
            for (kind, level, key, vowel), values in groups.items() if key == method}
    rows, pairs = [], []
    for row, cases in prior.summarize(view):
        if method == "kalman":
            row["max_covariance_error"] = base.fmt(max(c["covariance"] for c in cases))
        rows.append(row)
        if row["snr_db"] is not None:
            for ref in references:
                pairs.append(dict(noise=row["noise"], snr_db=row["snr_db"],
                                  vowel=row["vowel"], signals=len(cases), reference=ref,
                                  **prior.paired(cases, ref)))
    return rows, pairs


def run(output, workers=1):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(evaluate, enumerate(conditions()), chunksize=4)
        for expected, (condition, rows) in zip(conditions(), results, strict=True):
            if condition != expected:
                raise ValueError("Unexpected panel order")
            for key, row in rows.items():
                groups[(*key, condition.vowel)].append(row)
    prior.check_replay(list(base.summarize(groups)))
    controls, comparisons = tables(groups, "wiener", prior.REFERENCES)
    check_replay("wiener_62.csv", controls, 42)
    check_replay("wiener_pairs_62.csv", comparisons, 72)
    rows, pairs = tables(groups, "kalman", REFERENCES)
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"kalman_66.csv", rows)
    write_csv(output/"kalman_pairs_66.csv", pairs)
    goals = [r["goal_met"] for r in rows if r["goal_met"] != ""]
    print("6.1 and 6.2 replays matched. Kalman goals met:", sum(goals), "of", len(goals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
