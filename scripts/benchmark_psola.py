"""5.7: paired synthetic TD-PSOLA evaluation. No audio or model files are written."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from scripts import benchmark_griffin_lim as prior
from scripts.benchmark_vocoder import yin
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import formant_tracking, lpc_synthesis, psola
from signal_lab.controlled_speech import FS, ONSET, STEADY, SNR, conditions, stimuli

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "74d3f0ba275210c8d2cd84a86410396efaa19c328b6fa7920ffa202297670abf"
CONTROLS = "5d676f96aae5bc0bbf2dc411aa86c6500599e300f154d8e96e2f50942314c486"
ROUTES = ((1., 1.), (.8, 1.), (1.25, 1.), (1., .8), (1., 1.25), (.8, 1.25), (1.25, .8))


def verify():
    prior.verify()
    manifest = ROOT/"docs/psola_controls_57.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/psola_protocol_57.md") != PROTOCOL:
        raise ValueError("Changed 5.7 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def check(x, result, duration):
    y = result.samples
    if (y.shape != (round(len(x)*duration),) or not np.isfinite(y).all()
            or np.max(abs(y)) > np.max(abs(x))+1e-10):
        raise ArithmeticError("Invalid waveform")
    for marks, length in ((result.analysis, len(x)), (result.synthesis, len(y))):
        if np.any(np.diff(marks) <= 0) or np.any((marks < 0) | (marks >= length)):
            raise ArithmeticError("Invalid epoch sequence")
    if (len(result.sources) != len(result.synthesis) or np.any(np.diff(result.sources) < 0)
            or not np.isin(result.sources, result.analysis).all()):
        raise ArithmeticError("Invalid grain assignment")


def formants(wave, duration):
    tracks = formant_tracking.track(wave[round(STEADY*duration):]).smoothed
    valid = tracks[np.isfinite(tracks).all(axis=1)]
    return np.median(valid, axis=0) if len(valid) else np.full(3, np.nan)


def evaluate(case):
    condition, snr, x = case
    reference = formants(x, 1.)
    rows = {}
    for p, d in ROUTES:
        result = psola.transform(x, pitch=p, duration=d)
        check(x, result, d)
        y = result.samples
        if p == d == 1:
            lpc = lpc_synthesis.reconstruct(lpc_synthesis.analyze(x, FS))
            identity = np.max(abs(y-x))
            control = np.max(abs(y-lpc))
            if not max(identity, control) <= 1e-8 or not np.isfinite(lpc).all():
                raise ArithmeticError("Failed identity or residual comparison")
        onset = round(ONSET*d)
        centers, hz = yin(y, onset, slice(None))
        goal = condition.pitch*p*(1.05-.1*centers/(.24*d))
        _, early = yin(y[:onset], 0, slice(None))
        row = dict(hits=int(np.count_nonzero(abs(hz-goal) <= .05*goal)), windows=len(hz),
                   missing=int(np.isnan(hz).sum()), false_voiced=int(np.isfinite(early).sum()),
                   early_windows=len(early), no_marks=int(not len(result.synthesis)),
                   over=int(np.max(abs(y)) > 1), jump=np.max(abs(np.diff(y))),
                   shift=abs(formants(y, d)-reference))
        if p == d == 1:
            row.update(identity=identity, control=control)
        rows[p, d] = row
    return condition, snr, rows


def fmt(value):
    return f"{value:.10g}"


def summarize(groups):
    for snr, (p, d) in product(SNR, ROUTES):
        for vowel in ("all", *"aeiou"):
            cases = [r for v in ("aeiou" if vowel == "all" else vowel)
                     for r in groups[snr, p, d, v]]
            if len(cases) != (240 if vowel == "all" else 48):
                raise ValueError("Wrong 4.7 panel composition")
            row = dict(panel="clean" if snr is None else f"{snr}dB", pitch=p,
                       duration=d, vowel=vowel, signals=len(cases))
            for key in ("hits", "windows", "missing", "false_voiced", "early_windows",
                        "no_marks", "over"):
                row[key] = sum(c[key] for c in cases)
            threshold = .90 if snr is None else .75
            row["goal_met"] = int(row["hits"] >= threshold*row["windows"]) if vowel == "all" else ""
            jumps = [r["jump"] for r in cases]
            row.update(median_jump=fmt(np.median(jumps)), max_jump=fmt(max(jumps)))
            pairs = [r["shift"] for r in cases if np.isfinite(r["shift"]).all()]
            row["pairs"] = len(pairs)
            for i in range(3):
                row[f"shift_f{i+1}_hz"] = fmt(np.median([s[i] for s in pairs])) if pairs else ""
            for key in ("identity", "control"):
                row[key] = fmt(max(r[key] for r in cases)) if p == d == 1 else ""
            yield row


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
            for (p, d), row in rows.items():
                groups[snr, p, d, condition.vowel].append(row)
    results = list(summarize(groups))
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"psola_57.csv", results)
    print("F0 goals met:", sum(row["goal_met"] for row in results if row["vowel"] == "all"),
          "of", len(ROUTES)*len(SNR))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
