"""4.9.4: frozen F3 reliability audit, by whole synthetic configuration."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_context as context
from signal_lab.f3_regressions import compare, describe, reconstruct
from signal_lab.f3_reliability import INDICATORS, discrimination, indicators, upper_quartile

benchmark = context.benchmark
previous = context.previous
MANIFEST = "03c0dd173410ef7350337dd0e60fe7e03966b276b5576cb1735f3cd0d4bcb871"
SPLITS = {"explore": 16, "contrast": 8}
KEY = ("config", "draw", "seed", "frame", "selector", "bank")


def verify():
    context.verify()
    manifest = ROOT/"docs/formant_context_493.sha256"
    if context.width.prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.9.3 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if context.width.prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def split(condition):
    if (condition.vowel != "i" or condition.entry_db != 0
            or condition.length_ratio not in (.9, 1., 1.1)):
        raise ValueError("Unexpected paired source")
    return "contrast" if condition.length_ratio == 1. else "explore"


def check_panel(tasks):
    configs = set()
    seeds = set()
    counts = defaultdict(int)
    for config, condition, _, _ in tasks:
        counts[split(condition)] += 1
        configs.add(config)
        seeds.update(benchmark.noise_seed(config, d) for d in benchmark.DRAWS)
    if counts != SPLITS or len(configs) != 24 or len(seeds) != 480:
        raise ValueError("Incomplete or overlapping panel")


def evaluate(task):
    config, condition, source, _ = task
    rows, controls = [], []
    for draw in benchmark.DRAWS:
        seed = benchmark.noise_seed(config, draw)
        waves, _ = benchmark.paired_mix(source, seed)
        times, banks, _ = benchmark.infer(waves["weak"])
        indices = np.flatnonzero(context.width.prior.masks(times)["transition"]).tolist()
        if indices != list(range(8, 14)):
            raise ArithmeticError("Transition grid changed")
        ref = condition.reference(times)
        for selector in benchmark.SELECTORS:
            traces = {k: banks[k].paths[selector] for k in previous.NAMES}
            histories = {k: reconstruct(t, banks[k].pools) for k, t in traces.items()}
            for k, trace in traces.items():
                context.width.protect(trace, histories[k])
            for i in indices:
                risks = {k: indicators(traces[k], histories[k], banks[k].pools[i], i)
                         for k in previous.VARIANTS if banks[k].pools[i] is not None}
                target = float(ref[i, 2])
                obs = {k: describe(t, banks[k].pools, histories[k], i, target)
                       for k, t in traces.items()}
                for bank in previous.VARIANTS:
                    label = dict(config=config, draw=draw, seed=seed, frame=i,
                                 selector=selector, bank=bank)
                    pair = compare(obs["Burg"], obs[bank])
                    controls.append(dict(**label, target_hz=target, **pair))
                    if bank in risks:
                        rows.append(dict(**label, split=split(condition), **risks[bank],
                                         target_hz=target, error=1-pair["new_dp"],
                                         own_final=pair["new_final_hz"], common=pair["base_detected"]))
    return controls, rows


def key(row):
    return tuple(str(row[k]) for k in KEY)


def join_outcomes(controls, rows):
    """Join archived interventions only after the independent scores are fixed."""
    context.width.replay(controls)
    reference = previous.read("formant_context_frames_493.csv")
    frozen = {key(r): r for r in reference}
    expected = {key(r) for r in controls if r["new_detected"]}
    if len(reference) != 11256 or len(frozen) != len(reference):
        raise ArithmeticError("Invalid 4.9.3 archive")
    for r in rows:
        k = key(r)
        if k not in expected:
            raise ArithmeticError("Unexpected or duplicate detection")
        expected.remove(k)
        if r["error"] != int(abs(r["dp"]-r["target_hz"]) > 100):
            raise ArithmeticError("Wrong DP label")
        old = frozen.pop(k, None)
        if (old is not None) != bool(r["common"]):
            raise ArithmeticError("Different common detections")
        r["center_delta"] = None
        if old is not None:
            if any(str(r[c]) != old[c] for c in ("start", "stop", "dp", "target_hz", "own_final")):
                raise ArithmeticError("4.9.3 path changed")
            trial = float(old["center_final"])
            r["center_delta"] = (int(abs(trial-r["target_hz"]) <= 100)
                                 - int(abs(r["own_final"]-r["target_hz"]) <= 100))
    if expected or frozen:
        raise ArithmeticError("Incomplete detections")


def metrics(rows, name, cutoff):
    scores = [r[name] for r in rows]
    labels = [r["error"] for r in rows]
    auc, ap = discrimination(scores, labels)
    alerts = [r for r in rows if r[name] >= cutoff]
    tp = sum(r["error"] for r in alerts)
    fp = len(alerts)-tp
    errors, hits = sum(labels), len(rows)-sum(labels)
    common = [r["center_delta"] for r in rows if r["common"]]
    flagged = [r["center_delta"] for r in alerts if r["common"]]
    return dict(n=len(rows), errors=errors, hits=hits, prevalence=errors/len(rows),
                auc=auc, ap=ap, cutoff=cutoff, alerts=len(alerts), tp=tp, fp=fp,
                recall=tp/errors if errors else None, fpr=fp/hits if hits else None,
                precision=tp/len(alerts) if alerts else None, common=len(common),
                gains=common.count(1), losses=common.count(-1), common_alerts=len(flagged),
                flagged_gains=flagged.count(1), flagged_losses=flagged.count(-1))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["selector"], r["bank"], r["split"], r["stratum"]].append(r)
    coverage, summary, configs = [], [], []
    for selector in benchmark.SELECTORS:
        for bank in previous.VARIANTS:
            for part, count in SPLITS.items():
                route = dict(selector=selector, bank=bank, split=part)
                cells = {s: groups[selector, bank, part, s] for s in INDICATORS}
                sizes = {s: len(items) for s, items in cells.items()}
                n = count*len(benchmark.DRAWS)*6
                coverage.append(dict(**route, total=n, missing=n-sum(sizes.values()), **sizes))
                for stratum, items in cells.items():
                    if not items:
                        continue
                    calibration = groups[selector, bank, "explore", stratum]
                    by_config = defaultdict(list)
                    for r in items:
                        by_config[r["config"]].append(r)
                    for name in INDICATORS[stratum]:
                        cutoff = upper_quartile(r[name] for r in calibration)
                        label = dict(**route, stratum=stratum, indicator=name)
                        summary.append(dict(**label, **metrics(items, name, cutoff)))
                        for config, chunk in sorted(by_config.items()):
                            configs.append(dict(**label, config=config, **metrics(chunk, name, cutoff)))
    return dict(frames=rows, coverage=coverage, summary=summary, configs=configs)


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in benchmark.previous.baseline.panel() if t[1].entry_db == 0]
    check_panel(tasks)
    controls, rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for original, cases in pool.map(evaluate, tasks):
            controls.extend(original)
            rows.extend(cases)
    join_outcomes(controls, rows)
    tables = summarize(rows)
    verify()
    output.mkdir(mode=0o700)
    for name, records in tables.items():
        context.width.prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
