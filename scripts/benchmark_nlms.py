"""6.4: compare normalized and fixed-step LMS on identical channel pairs."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from scripts import benchmark_lms as prior
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import adaptive_panel as panel, controlled_speech as speech
from signal_lab.nlms import NLMS

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "5e0b3d1db7b70ae52663726a0982e790cbea07e69c78514f1ae13768bdbe49fc"
CONTROLS = "f7824c921221bcc398988a039f923a8015173a2df33914bcc6e72891c2474332"
OUTCOMES = ("worse", "tied", "improved")


def verify():
    prior.verify()
    manifest = ROOT/"docs/nlms_controls_64.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/nlms_protocol_64.md") != PROTOCOL:
        raise ValueError("Changed 6.4 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def check_replay(rows):
    with (ROOT/"docs/lms_63.csv").open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    if len(expected) != 72 or len(rows) != len(expected):
        raise ValueError("Incomplete 6.3 replay")
    for row, original in zip(rows, expected, strict=True):
        for key, value in original.items():
            actual = str(row[key])
            if actual == value:
                continue
            if (actual and value and key.startswith(("median_", "p10_", "max_", "reduction_"))
                    and abs(float(actual)-float(value)) <= 1e-8):
                continue
            raise ArithmeticError(f"Changed LMS aggregate: {key}")


def measure(pair, arm):
    aux = pair.auxiliary(arm)
    result = panel.responses(pair, arm, NLMS)
    stream = NLMS()
    blocks = [slice(i, i+panel.BLOCK) for i in range(0, len(aux), panel.BLOCK)]
    joined = np.concatenate([stream.process(pair.mixture[s], aux[s]).samples for s in blocks])
    if any(a.shape != pair.clean.shape or not np.isfinite(a).all()
           for a in (result.samples, result.voice, result.residual, joined)):
        raise ArithmeticError("Invalid NLMS response")
    additive = np.max(abs(result.samples-(result.voice+result.residual)))
    chunk = np.max(abs(result.samples-joined))
    if max(additive, chunk) > 1e-8:
        raise ArithmeticError("Invalid NLMS decomposition or block state")
    noise = pair.mixture-pair.clean
    error = result.voice-pair.clean
    first, last = slice(None, 2*panel.BLOCK), slice(-2*panel.BLOCK, None)
    return dict(delta=panel.attenuation(noise, result.samples-pair.clean),
                distortion=100*np.sqrt((error @ error)/(pair.clean @ pair.clean)),
                attenuation=panel.attenuation(noise, result.residual),
                change=(panel.attenuation(noise[last], result.residual[last])
                        - panel.attenuation(noise[first], result.residual[first])),
                curve=panel.curve(noise, result.residual), additive=additive, chunk=chunk,
                over=int(np.max(abs(result.samples)) > 1))


def evaluate(indexed):
    index, condition = indexed
    cases = panel.panel(index, condition)
    clean = next(iter(cases.values())).clean
    identity = np.max(abs(NLMS().process(clean, np.zeros_like(clean)).samples-clean))
    if not identity <= 1e-8:
        raise ArithmeticError("Failed null-reference control")
    fixed, normalized = {}, {}
    for (kind, level), pair in cases.items():
        if not abs(panel.attenuation(pair.clean, pair.mixture-pair.clean)-level) <= 1e-8:
            raise ArithmeticError("Wrong primary SNR")
        for arm in panel.ARMS:
            fixed[kind, level, arm] = prior.measure(pair, arm)
            normalized[kind, level, arm] = measure(pair, arm)
        for rows in (fixed, normalized):
            target = rows[kind, level, "synchronous"]
            target["advantage"] = target["delta"]-rows[kind, level, "independent"]["delta"]
    return condition, identity, fixed, normalized


def paired(cases):
    """Keep the joint outcomes: a win over LMS can still be worse than bypass."""
    base, new = np.array([(a["delta"], b["delta"]) for a, b in cases]).T
    diff = new-base
    row = dict(signals=len(cases), wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
               losses=int((diff < 0).sum()))
    for key, unit in (("delta", "db"), ("attenuation", "db"), ("change", "db"), ("distortion", "pp")):
        row[f"median_{key}_diff_{unit}"] = prior.fmt(np.median([b[key]-a[key] for a, b in cases]))
    for i, j in product(range(3), repeat=2):
        match = (np.sign(base) == i-1) & (np.sign(new) == j-1)
        row[f"{OUTCOMES[i]}_to_{OUTCOMES[j]}"] = int(match.sum())
    return row


def comparisons(fixed, normalized):
    for kind, level, arm in product(panel.NOISES, panel.LEVELS, panel.ARMS):
        for vowel in ("all", *"aeiou"):
            cases = []
            for v in ("aeiou" if vowel == "all" else vowel):
                key = kind, level, arm, v
                cases.extend(zip(fixed[key], normalized[key], strict=True))
            yield dict(noise=kind, snr_db=level, arm=arm, vowel=vowel, **paired(cases))


def run(output, workers=1):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    fixed, normalized = defaultdict(list), defaultdict(list)
    controls = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(evaluate, enumerate(speech.conditions()), chunksize=2)
        for expected, (condition, identity, old, new) in zip(speech.conditions(), results, strict=True):
            if condition != expected or old.keys() != new.keys():
                raise ValueError("Unpaired designs")
            controls.append(identity)
            for key in old:
                fixed[(*key, condition.vowel)].append(old[key])
                normalized[(*key, condition.vowel)].append(new[key])
    check_replay(list(prior.summarize(fixed)))
    rows = list(prior.summarize(normalized))
    pairs = list(comparisons(fixed, normalized))
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"nlms_64.csv", rows)
    write_csv(output/"nlms_pairs_64.csv", pairs)
    print("LMS replay matched. Null controls:", len(controls), "max error:", prior.fmt(max(controls)))
    for key in ("snr_goal", "convergence_goal"):
        goals = [r[key] for r in rows if r[key] != ""]
        print(key, sum(goals), "of", len(goals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
