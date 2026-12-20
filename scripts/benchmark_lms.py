"""6.3: paired adaptive cancellation and independent-reference negative control."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from scripts import benchmark_wiener as prior
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import adaptive_panel as panel, controlled_speech as speech
from signal_lab.lms import LMS

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "f3466f4ecd69fa9b040e959ad23efb92a1a7aa8b1a6df341c8db3f3836c011fe"
CONTROLS = "103240fe074eaeaa28da7a0c486ece1e4cf1d63f98162d4123828309a7b23347"


def verify():
    prior.verify()
    manifest = ROOT/"docs/lms_controls_63.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/lms_protocol_63.md") != PROTOCOL:
        raise ValueError("Changed 6.3 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def measure(pair, arm):
    aux = pair.auxiliary(arm)
    result = panel.responses(pair, arm, LMS)
    stream = LMS()
    blocks = [slice(i, i+panel.BLOCK) for i in range(0, len(aux), panel.BLOCK)]
    joined = np.concatenate([stream.process(pair.mixture[s], aux[s]).samples for s in blocks])
    if any(a.shape != pair.clean.shape or not np.isfinite(a).all()
           for a in (result.samples, result.voice, result.residual, joined)):
        raise ArithmeticError("Invalid response")
    additive = np.max(abs(result.samples-(result.voice+result.residual)))
    chunk = np.max(abs(result.samples-joined))
    if max(additive, chunk) > 1e-8:
        raise ArithmeticError("Invalid decomposition or block state")

    noise = pair.mixture-pair.clean
    delta = panel.attenuation(noise, result.samples-pair.clean)
    error = result.voice-pair.clean
    first = slice(None, 2*panel.BLOCK)
    last = slice(-2*panel.BLOCK, None)
    change = (panel.attenuation(noise[last], result.residual[last])
              - panel.attenuation(noise[first], result.residual[first]))
    return dict(delta=delta, distortion=100*np.sqrt((error @ error)/(pair.clean @ pair.clean)),
                attenuation=panel.attenuation(noise, result.residual), change=change,
                curve=panel.curve(noise, result.residual), additive=additive, chunk=chunk,
                over=int(np.max(abs(result.samples)) > 1))


def evaluate(indexed):
    index, condition = indexed
    cases = panel.panel(index, condition)
    clean = next(iter(cases.values())).clean
    identity = np.max(abs(LMS().process(clean, np.zeros_like(clean)).samples-clean))
    if not identity <= 1e-8:
        raise ArithmeticError("Failed null-reference control")
    rows = {}
    for (kind, level), pair in cases.items():
        if not abs(panel.attenuation(pair.clean, pair.mixture-pair.clean)-level) <= 1e-8:
            raise ArithmeticError("Wrong primary SNR")
        for arm in panel.ARMS:
            rows[kind, level, arm] = measure(pair, arm)
        target = rows[kind, level, "synchronous"]
        target["advantage"] = target["delta"]-rows[kind, level, "independent"]["delta"]
    return condition, identity, rows


def fmt(value):
    if not np.isfinite(value):
        raise ArithmeticError("Nonfinite metric")
    return f"{value:.10g}"


def summarize(groups):
    for kind, level, arm in product(panel.NOISES, panel.LEVELS, panel.ARMS):
        for vowel in ("all", *"aeiou"):
            cases = [r for v in ("aeiou" if vowel == "all" else vowel)
                     for r in groups[kind, level, arm, v]]
            if len(cases) != (240 if vowel == "all" else 48):
                raise ValueError("Wrong panel composition")
            delta = np.array([r["delta"] for r in cases])
            change = np.median([r["change"] for r in cases])
            wins = int((delta > 0).sum())
            row = dict(noise=kind, snr_db=level, arm=arm, vowel=vowel, signals=len(cases),
                       median_delta_db=fmt(np.median(delta)),
                       p10_delta_db=fmt(np.percentile(delta, 10)),
                       improved=wins, tied=int((delta == 0).sum()), worse=int((delta < 0).sum()),
                       median_voice_error_pct=fmt(np.median([r["distortion"] for r in cases])),
                       median_noise_reduction_db=fmt(np.median([r["attenuation"] for r in cases])),
                       median_change_db=fmt(change), median_advantage_db="",
                       over=sum(r["over"] for r in cases),
                       max_additive=fmt(max(r["additive"] for r in cases)),
                       max_chunk=fmt(max(r["chunk"] for r in cases)),
                       snr_goal="", convergence_goal="")
            if arm == "synchronous":
                row["median_advantage_db"] = fmt(np.median([r["advantage"] for r in cases]))
                if vowel == "all":
                    row["snr_goal"] = int(np.median(delta) > 0 and wins >= .75*len(cases))
                    row["convergence_goal"] = int(change > 0)
            curve = np.median([r["curve"] for r in cases], axis=0)
            if curve.shape != (8,):
                raise ArithmeticError("Expected eight blocks")
            for i, reduction in enumerate(curve):
                row[f"reduction_{i*40}_{(i+1)*40}_ms_db"] = fmt(reduction)
            yield row


def run(output, workers=1):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups = defaultdict(list)
    controls = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(evaluate, enumerate(speech.conditions()), chunksize=2)
        for expected, (condition, identity, values) in zip(speech.conditions(), results, strict=True):
            if condition != expected:
                raise ValueError("Unexpected design order")
            controls.append(identity)
            for key, row in values.items():
                groups[(*key, condition.vowel)].append(row)
    rows = list(summarize(groups))
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"lms_63.csv", rows)
    print("Null-reference controls:", len(controls), "max error:", fmt(max(controls)))
    for key in ("snr_goal", "convergence_goal"):
        goals = [r[key] for r in rows if r[key] != ""]
        print(key, sum(goals), "of", len(goals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
