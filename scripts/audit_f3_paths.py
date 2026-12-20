"""4.9.5: trace coherent F3 errors without changing the production estimators."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_reliability as prior
from signal_lab import robust_lpc as lpc
from signal_lab.f3_paths import (CAUSES, COSTS, FILTERS, coherent, diagnose,
                                 episodes, reconstruct_bank)
from signal_lab.f3_regressions import reconstruct
from signal_lab.f3_reliability import indicators
from signal_lab.formant_assignment import EPS

MANIFEST = "b220bad10ad16e8c4f9222c7b31e394b6a5b2292759cee0e61ca00bcc621d82c"


def verify():
    prior.verify()
    manifest = ROOT/"docs/formant_reliability_494.sha256"
    if prior.context.width.prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.9.4 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.context.width.prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def evaluate(task):
    config, condition, source, _ = task
    rows, runs = [], []
    for draw in prior.benchmark.DRAWS:
        seed = prior.benchmark.noise_seed(config, draw)
        waves, _ = prior.benchmark.paired_mix(source, seed)
        panel = lpc.prepare(waves["weak"], lpc.FS)
        indices = np.flatnonzero(prior.context.width.prior.masks(panel.times)["transition"]).tolist()
        if indices != list(range(8, 14)):
            raise ArithmeticError("Transition grid changed")
        models, _ = lpc.estimators(panel)
        for bank in prior.previous.VARIANTS:
            result = lpc.track_bank(panel, models[bank])
            roots, selectors = reconstruct_bank(panel, models[bank], result)
            ref = condition.reference(panel.times)
            for selector, pools in selectors.items():
                label = dict(config=config, draw=draw, seed=seed, bank=bank, selector=selector,
                             split=prior.split(condition))
                trace = result.paths[selector]
                history = reconstruct(trace, pools)
                prior.context.width.protect(trace, history)
                block = []
                for i in indices:
                    if pools[i] is None:
                        continue
                    risk = indicators(trace, history, pools[i], i)
                    target = float(ref[i, 2])
                    details = diagnose(pools, roots[i], trace, i, target)
                    final = float(trace.final[i, 2])
                    strict = (risk["neighbors"] == 2 and
                              np.max(abs(np.diff(trace.measured[i-1:i+2, 2]))) <= 100)
                    block.append(dict(**label, frame=i, **risk, target_hz=target, **details,
                                      error=int(abs(details["offset"]) > 100), own_final=final,
                                      final_hit=int(abs(final-target) <= 100), strict=int(strict),
                                      run_start=None))
                for run in episodes(block):
                    runs.append(dict(**label, **run))
                rows.extend(block)
    return rows, runs


def validate(rows):
    read = prior.previous.read
    expected = {prior.key(r): r for r in read("formant_reliability_frames_494.csv")}
    local = {prior.key(r): r for r in read("formant_regressions_frames_491.csv")
             if r["new_detected"] == "1"}
    if len(expected) != 11496 or expected.keys() != local.keys():
        raise ArithmeticError("Different archive coverage")
    for r in rows:
        key = prior.key(r)
        old = expected.pop(key, None)
        if old is None or any(("" if r[k] is None else str(r[k])) != v
                              for k, v in old.items() if k not in ("common", "center_delta")):
            raise ArithmeticError(f"4.9.4 detection mismatch: {key}")
        if (str(r["local"]) != local[key]["new_local_hz"]
                or int(r["eligible"] > 0) != int(local[key]["new_available"])):
            raise ArithmeticError("4.9.1 local or availability mismatch")
    if expected:
        raise ArithmeticError("Incomplete replay")


def breakdown(items):
    counts = Counter(r["cause"] for r in items)
    filters = Counter(r["gate"] for r in items)
    if sum(counts[k] for k in CAUSES) != len(items) or sum(filters[k] for k in FILTERS) != counts["filtered"]:
        raise ArithmeticError("Unbalanced cause counts")
    return dict(errors=len(items), low=sum(r["offset"] < 0 for r in items),
                high=sum(r["offset"] > 0 for r in items), recovered=sum(r["final_hit"] for r in items),
                **{k: counts[k] for k in CAUSES}, **{k: filters[k] for k in FILTERS})


def cost_summary(items):
    return dict(n=len(items), ties=sum(r["gap"] <= EPS for r in items),
                local_ties=sum(r["local_gap"] <= EPS for r in items),
                center_better=sum(r["point"] < -EPS for r in items),
                local_sum_better=sum(r["point"]+r["exterior"] < -EPS for r in items),
                f3_penalty=sum(r["edge_f3"] > EPS for r in items),
                **{k: median(r[k] for r in items) for k in COSTS})


def summarize(rows, runs):
    frames = [r for r in rows if coherent(r)]
    groups, paths = defaultdict(list), defaultdict(list)
    for data, destination in ((frames, groups), (runs, paths)):
        for r in data:
            route = (r["selector"], r["bank"], r["split"])
            for config in ("all", r["config"]):
                destination[*route, config].append(r)
    summary, costs = [], []
    for key, centers in groups.items():
        label = dict(zip(("selector", "bank", "split", "config"), key, strict=True))
        errors = [r for r in centers if r["error"]]
        blocks = paths[key]
        if sum(r["centers"] for r in blocks) != len(errors):
            raise ArithmeticError("Wrong episode count")
        for subset, selected in (("all", errors), ("large", [r for r in errors if abs(r["offset"]) > 350]),
                                 ("strict", [r for r in errors if r["strict"]])):
            relevant = { (r["config"], r["draw"], r["run_start"]) for r in selected }
            matched = [r for r in blocks if (r["config"], r["draw"], r["start"]) in relevant]
            if len(matched) != len(relevant):
                raise ArithmeticError("Unmatched runs")
            summary.append(dict(**label, subset=subset, centers=len(centers),
                                strict_centers=sum(r["strict"] for r in centers),
                                **breakdown(selected), runs=len(matched),
                                persistent=sum(r["length"] >= 3 for r in matched),
                                no_alternative=sum(not r["available"] for r in matched),
                                always_available=sum(r["available"] == r["length"] for r in matched)))
            if key[-1] == "all":
                for cause in ("local_miss", "dp_loss"):
                    cases = [r for r in selected if r["cause"] == cause]
                    if cases:
                        costs.append(dict(**label, subset=subset, cause=cause, **cost_summary(cases)))
    return dict(frames=frames, runs=runs, summary=summary, costs=costs)


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in prior.benchmark.previous.baseline.panel() if t[1].entry_db == 0]
    prior.check_panel(tasks)
    rows, runs = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for block, episodes_found in pool.map(evaluate, tasks):
            rows.extend(block)
            runs.extend(episodes_found)
    validate(rows)
    tables = summarize(rows, runs)
    verify()
    output.mkdir(mode=0o700)
    for name, records in tables.items():
        prior.context.width.prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
