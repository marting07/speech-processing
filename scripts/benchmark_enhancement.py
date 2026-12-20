"""6.1: paired spectral subtraction benchmark. Writes only aggregate metrics."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import benchmark_psola as prior
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import enhancement_panel as panel, spectral_subtraction as ss
from signal_lab.controlled_speech import conditions

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "a111136353827f72397365515b0f5c75e4f09bd3a76edb5386b6745c9689dcaa"
CONTROLS = "ac3f9cef37cd07e7fd71f899eac56afc1029a38b27192d41407bd05a6e0be09f"
METHODS = ("direct", "magnitude", "power")


def verify():
    prior.verify()
    manifest = ROOT/"docs/enhancement_controls_61.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/enhancement_protocol_61.md") != PROTOCOL:
        raise ValueError("Changed 6.1 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def energy(x):
    return float(x @ x)


def db_ratio(a, b):
    return 10*np.log10(energy(a)/energy(b))


def measure(pair, level, method):
    x, mix = pair.clean, pair.mixture
    noise = mix-x
    if level is not None and (abs(db_ratio(x, noise)-level) > 1e-8 or
                              abs(np.mean(noise**2)-np.mean(pair.calibration**2)) > 1e-12):
        raise ArithmeticError("Unexpected SNR or calibration level")
    if method == "direct":
        y, voice, residual = mix, x, noise
    else:
        result = ss.subtract(mix, pair.calibration, method)
        y = result.samples
        voice = ss.apply_gain(x, result.gain)
        residual = ss.apply_gain(noise, result.gain)
    if any(a.shape != x.shape or not np.isfinite(a).all() for a in (y, voice, residual)):
        raise ArithmeticError("Invalid output")
    error = np.max(abs(y-(voice+residual)))
    if error > 1e-8 or (level is None and np.max(abs(y-x)) > 1e-8):
        raise ArithmeticError("Failed additive or clean control")
    row = dict(additive=error, over=int(np.max(abs(y)) > 1),
               distortion=100*np.sqrt(energy(voice-x)/energy(x)))
    if level is None:
        row["identity"] = np.max(abs(y-x))
    else:
        row.update(delta=db_ratio(noise, y-x), attenuation=db_ratio(noise, residual))
    return row


def evaluate(indexed):
    index, condition = indexed
    pairs = panel.panel(index, condition)
    return condition, {(kind, db, method): measure(pairs[kind, db], db, method)
                       for kind, db in panel.PANELS for method in METHODS}


def fmt(value):
    if not np.isfinite(value):
        raise ArithmeticError("Nonfinite metric")
    return f"{value:.10g}"


def summarize(groups):
    for kind, level in panel.PANELS:
        for method in METHODS:
            for vowel in ("all", *"aeiou"):
                cases = [row for v in ("aeiou" if vowel == "all" else vowel)
                         for row in groups[kind, level, method, v]]
                if len(cases) != (240 if vowel == "all" else 48):
                    raise ValueError("Wrong panel composition")
                row = dict(noise=kind, snr_db=level, method=method, vowel=vowel, signals=len(cases),
                           over=sum(c["over"] for c in cases),
                           max_additive=fmt(max(c["additive"] for c in cases)),
                           median_voice_error_pct=fmt(np.median([c["distortion"] for c in cases])),
                           max_identity="", median_delta_db="", p10_delta_db="", improved="",
                           tied="", worse="", median_noise_reduction_db="", goal_met="")
                if level is None:
                    row["max_identity"] = fmt(max(c["identity"] for c in cases))
                else:
                    delta = np.array([c["delta"] for c in cases])
                    wins = int((delta > 0).sum())
                    row.update(median_delta_db=fmt(np.median(delta)),
                               p10_delta_db=fmt(np.percentile(delta, 10)), improved=wins,
                               tied=int((delta == 0).sum()), worse=int((delta < 0).sum()),
                               median_noise_reduction_db=fmt(np.median([c["attenuation"] for c in cases])))
                    if vowel == "all" and method != "direct":
                        row["goal_met"] = int(np.median(delta) > 0 and wins >= .75*len(cases))
                yield row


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
    rows = list(summarize(groups))
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"enhancement_61.csv", rows)
    goals = [r["goal_met"] for r in rows if r["goal_met"] != ""]
    print("Global goals met:", sum(goals), "of", len(goals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
