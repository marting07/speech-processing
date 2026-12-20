"""4.9.1: paired F3 regression audit of the frozen weak-entry panel."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_robust_lpc as previous
from signal_lab.f3_regressions import FILTER, STAGES, compare, describe, reconstruct

prior = previous.prior
read = previous.previous.baseline.read
MANIFEST = "15752ed9296cbc434c8442cb9024606f133de7df0c4f99d97967bc3cbb05f1e4"
VARIANTS = ("LPC-B", "LPC-C")
NAMES = ("Burg", *VARIANTS)
PARTS = ("supply", "selection", "path", "smoothing")


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_robust_49.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.9 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def evaluate(task):
    config, condition, source, _ = task
    if condition.vowel != "i" or condition.entry_db != 0:
        raise ValueError("Expected paired /i/ source")
    controls, cases = [], []
    for draw in previous.DRAWS:
        seed = previous.noise_seed(config, draw)
        waves, _ = previous.paired_mix(source, seed)
        times, banks, _ = previous.infer(waves["weak"])
        indices = np.flatnonzero(prior.masks(times)["transition"]).tolist()
        if indices != list(range(8, 14)):
            raise ArithmeticError("Unexpected transition grid")
        ref = condition.reference(times)
        for selector in previous.SELECTORS:
            histories = {k: reconstruct(banks[k].paths[selector], banks[k].pools) for k in NAMES}
            for i in indices:
                label = dict(config=config, draw=draw, seed=seed, frame=i, selector=selector)
                observations = {}
                for name in NAMES:
                    result = banks[name]
                    score = previous.score(result, selector, i, ref[i])
                    controls.append(dict(**label, bank=name, level="weak", **score))
                    obs = describe(result.paths[selector], result.pools, histories[name], i, ref[i, 2])
                    for k in ("detected", *STAGES):
                        metric = k if k in ("detected", "available") else k+"_f3"
                        if score[metric] != obs[k]:
                            raise ArithmeticError("Reconstructed decision mismatch")
                    observations[name] = obs
                for name in VARIANTS:
                    cases.append(dict(**label, bank=name, target_hz=float(ref[i, 2]),
                                      **compare(observations["Burg"], observations[name])))
    return controls, cases


def replay(rows):
    expected = {}
    for r in read("formant_robust_frames_49.csv"):
        if r["level"] == "weak" and r["bank"] in NAMES:
            expected[previous.key(r), r["bank"]] = r
    if len(expected) != 17280:
        raise ArithmeticError("Changed 4.9 denominator")
    for row in rows:
        current = {k: str(v) for k, v in row.items()}
        if expected.pop((previous.key(current), current["bank"]), None) != current:
            raise ArithmeticError("Different or duplicate 4.9 observation")
    if expected:
        raise ArithmeticError("Missing 4.9 observations")


def totals(items):
    sums = {k: sum(r[k] for r in items) for k in PARTS}
    for k in (*STAGES, "forward", "backward"):
        a, b = "base_"+k, "new_"+k
        sums["base_"+k] = sum(r[a] for r in items)
        sums["new_"+k] = sum(r[b] for r in items)
        sums["gain_"+k] = sum(r[b] > r[a] for r in items)
        sums["loss_"+k] = sum(r[b] < r[a] for r in items)
    net = sums["gain_final"]-sums["loss_final"]
    if net != sum(sums[k] for k in PARTS) or net != sums["new_final"]-sums["base_final"]:
        raise ArithmeticError("Inconsistent paired total")
    return dict(n=len(items), net=net, **sums)


def transitions(items, prefix):
    stats = {}
    for a, b in (("local", "dp"), ("dp", "final"), *zip(FILTER, FILTER[1:])):
        changes = Counter(r[prefix+"_"+b]-r[prefix+"_"+a] for r in items)
        stats[a+"_to_"+b+"_gain"] = changes[1]
        stats[a+"_to_"+b+"_loss"] = changes[-1]
    stats["gaps"] = sum(not r[prefix+"_detected"] for r in items)
    stats["fallback"] = sum(r[prefix+"_fallback"] for r in items)
    stats["isolated"] = sum(r[prefix+"_past"] == r[prefix+"_future"] == 0 for r in items)
    return stats


def summarize(rows):
    groups, patterns = defaultdict(list), Counter()
    fields = ("selector", "bank", "group", "event", "dp_pair",
              "base_sequence", "new_sequence", "base_filter", "new_filter")
    for r in rows:
        patterns[tuple(r[k] for k in fields)] += 1
        for factor in ("all", "group", "frame", "config", "draw"):
            groups[r["selector"], r["bank"], factor, r.get(factor, "all")].append(r)
    summary, flows = [], []
    for (selector, bank, factor, value), items in groups.items():
        label = dict(selector=selector, bank=bank, factor=factor, value=value)
        summary.append(dict(**label, **totals(items)))
        if factor in ("all", "group"):
            for event in ("all", "gain", "loss"):
                subset = items if event == "all" else [r for r in items if r["event"] == event]
                combos = Counter(r["dp_pair"] for r in subset)
                for prefix in ("base", "new"):
                    flows.append(dict(**label, event=event, side=prefix, n=len(subset),
                                      **{"dp_"+k: combos[k] for k in ("00", "01", "10", "11")},
                                      **transitions(subset, prefix)))
    paths = [dict(zip(fields, key, strict=True), n=n) for key, n in sorted(patterns.items())]
    return dict(frames=rows, summary=summary, flows=flows, patterns=paths)


def validate(summary):
    original = {(r["selector"], r["bank"], r["factor"], r["value"], r["metric"]): r
                for r in read("formant_robust_summary_49.csv")
                if r["level"] == "weak" and r["bank"] in VARIANTS}
    for row in summary:
        if row["factor"] == "group":
            continue
        keys = STAGES if row["factor"] == "all" else ("available", "final")
        for k in keys:
            metric = k if k == "available" else k+"_f3"
            old = original[row["selector"], row["bank"], row["factor"], str(row["value"]), metric]
            for name, prefix in (("control", "base"), ("count", "new"), ("gain", "gain"),
                                 ("loss", "loss")):
                if row["n"] != int(old["n"]) or row[prefix+"_"+k] != int(old[name]):
                    raise ArithmeticError("Changed paired 4.9 totals")


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in previous.previous.baseline.panel() if t[1].entry_db == 0]
    old, rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for controls, cases in pool.map(evaluate, tasks):
            old.extend(controls)
            rows.extend(cases)
    replay(old)
    tables = summarize(rows)
    validate(tables["summary"])
    verify()
    output.mkdir(mode=0o700)
    for name, records in tables.items():
        prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
