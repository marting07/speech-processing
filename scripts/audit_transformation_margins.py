"""7.1.2: paired F3 gains, losses and costs at fixed formant scale 0.90."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path

import numpy as np

from scripts import benchmark_transformation as prior
from signal_lab import consensus_variants, transformation_margins, voice_transform
from signal_lab.controlled_speech import SNR, STEADY, conditions, stimuli
from signal_lab.formant_costs import TERMS

DOCS = prior.ROOT/"docs"
PROTOCOL = "1e1523fc3226303ad001233462857bcdbbfed8bc42eb6a540a07dcd93bc2f17e"
CONTROLS = "347511356e1bcad5b0362c34da2662ab4b1f8dad74039dca966d50843f198a7b"
REFERENCE = "252ebb4ac6493a80f660fa30de64db5347f5d4fb0f4a8061911b23c466d95b33"
METHODS = ("4.5", *consensus_variants.VARIANTS, "oracle")
FIELDS = ("local_gap", "local_f1", "local_f2", "local_f3", *TERMS,
          "point", "exterior", "edge_f1", "edge_f2", "edge_f3", "path_gap")
TABLES = ("transformation_gains_712.csv", "transformation_margins_712.csv")
fmt = prior.control.fmt


def verify():
    prior.verify()
    manifest = DOCS/"transformation_margins_controls_712.sha256"
    if (prior.digest(manifest) != CONTROLS
            or prior.digest(DOCS/"transformation_margins_protocol_712.md") != PROTOCOL):
        raise ValueError("Changed 7.1.2 protocol or manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(prior.ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def errors(series, target):
    if series.shape != (14, 3):
        raise ValueError("Expected 14 triples")
    valid = series[np.isfinite(series).all(axis=1)]
    return abs(np.median(valid, axis=0)-target) if len(valid) else np.full(3, np.nan)


def evaluate(case):
    design, snr, x = case
    audio = voice_transform.transform(x, formants=.9).samples[STEADY:]
    _, series = consensus_variants.infer(audio)
    target = .9*design.parameters(STEADY)[0]
    oracle, viable, dp, events = transformation_margins.audit(audio, series["4.5"], target[2])
    series["oracle"] = oracle
    scores = {name: errors(s, target) for name, s in series.items()}
    hits = int((abs(series["4.5"][:, 2]-target[2]) <= 100).sum())
    return design, snr, (scores, viable, dp, hits, events)


def summarize(key, cases):
    scores, viable, dp, hits, events = zip(*cases)
    baseline = np.array([s["4.5"][2] <= 100 for s in scores])
    gains = []
    for method in METHODS:
        e = np.array([s[method] for s in scores])
        a, b, c = (e <= 100).T
        valid = np.isfinite(e).all(axis=1)
        gains.append(dict(key, method=method, valid=int(valid.sum()), f1=int(a.sum()),
                          f2=int(b.sum()), f3=int(c.sum()), joint=int((a & b & c).sum()),
                          gain=int((c & ~baseline).sum()), loss=int((~c & baseline).sum()),
                          delta_pp=fmt(100*(c.sum()-baseline.sum())/len(cases)),
                          error_f3_hz=fmt(np.median(e[valid, 2])) if valid.any() else ""))
    rows = [row for case in events for row in case]
    margins = dict(key, frames=len(cases)*14, viable=sum(viable), dp=sum(dp), hit=sum(hits),
                   missed=len(rows))
    for k in FIELDS:
        margins[k] = fmt(np.mean([r[k] for r in rows])) if rows else ""
    return gains, margins


def passes(index, method):
    if method not in consensus_variants.VARIANTS:
        raise ValueError("Only reference-free alternatives qualify")

    def net(panel, vowel, field):
        return index[panel, vowel, method][field]-index[panel, vowel, "4.5"][field]

    return (all(net(p, "all", k) >= 0 for p in ("clean", "20dB", "10dB") for k in ("f1", "f2"))
            and net("clean", "all", "f3") >= 0
            and all(net(p, "all", "f3") >= 12 and all(net(p, v, "f3") > 0 for v in "ou")
                    for p in ("20dB", "10dB")))


def check_replay(gains, margins, reference):
    base = {(r["panel"], r["vowel"]): r for r in gains if r["method"] == "4.5"}
    with (DOCS/"transformation_71.csv").open(newline="") as f:
        old = {(r["panel"], r["vowel"]): r for r in csv.DictReader(f)
               if float(r["pitch"]) == float(r["duration"]) == 1 and float(r["formants"]) == .9}
    if len(base) != 18 or old.keys() != base.keys():
        raise ValueError("Incomplete 7.1 replay")
    for key, row in base.items():
        if (row["valid"] != int(old[key]["pairs"])
                or not abs(float(row["error_f3_hz"])-float(old[key]["error_f3_hz"])) <= 1e-8):
            raise ArithmeticError("Changed 7.1 F3 result")
    if reference is None:
        return
    if prior.digest(reference) != REFERENCE:
        raise ValueError("Not the pinned 7.1.1 table")
    with reference.open(newline="") as f:
        original = {(r["panel"], r["vowel"]): r for r in csv.DictReader(f) if float(r["formants"]) == .9}
    for r in margins:
        key = r["panel"], r["vowel"]
        if (base[key]["f3"] != int(original[key]["signal_hits"])
                or any(r[k] != int(original[key][k]) for k in ("signals", "frames", "viable", "dp", "hit"))):
            raise ArithmeticError("Changed 7.1.1 F3 counts")


def run(output, workers=4, reference=None):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(evaluate, stimuli(), chunksize=2)
        for (design, snr, row), expected in zip(results, product(conditions(), SNR), strict=True):
            if (design, snr) != expected:
                raise ValueError("Unexpected stimulus order")
            for v in ("all", design.vowel):
                groups[snr, v].append(row)
    gains, margins = [], []
    for snr, v in product(SNR, ("all", *"aeiou")):
        cases = groups[snr, v]
        if len(cases) != (240 if v == "all" else 48):
            raise ValueError("Incomplete panel")
        key = dict(panel="clean" if snr is None else f"{snr}dB", vowel=v, signals=len(cases))
        rows, costs = summarize(key, cases)
        gains.extend(rows)
        margins.append(costs)
    check_replay(gains, margins, reference)
    index = {(r["panel"], r["vowel"], r["method"]): r for r in gains}
    qualifying = [m for m in consensus_variants.VARIANTS if passes(index, m)]
    verify()
    output.mkdir(mode=0o700)
    for name, rows in zip(TABLES, (gains, margins), strict=True):
        prior.write_csv(output/name, rows)
    print("7.1.1 cross-check:", "matched" if reference else "not requested")
    print("Qualifying variants:", qualifying)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--reference", type=Path, help="Optional pinned transformation_f3_711.csv")
    args = parser.parse_args()
    run(args.output, args.workers, args.reference)
