"""4.8.11: audit F3 candidate supply in the unmodified 4.8.10 noise panel."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_noise as previous
from signal_lab.f3_noise import CONFIGS, DRAWS, mix, noise_seed
from signal_lab.f3_supply import BANKS, OUTCOMES, analyze, measure

MANIFEST = "f6fa586001785300e48eabf8ddb2a7a3665f46e1943bccc5720ba92115f1b8de"
prior = previous.prior


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_noise_4810.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.10 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def replay_check(observations):
    frames, summary, draws = previous.summarize(observations)
    tables = dict(observations=observations, frames=frames, summary=summary, draws=draws,
                  paired=previous.paired(observations))
    for name, rows in tables.items():
        expected = previous.read(f"formant_noise_{name}_4810.csv")
        for row, old in zip(rows, expected, strict=True):
            if {k: str(v) for k, v in row.items()} != old:
                raise ArithmeticError(f"4.8.10 mismatch: {name}")


def evaluate(task):
    config, condition, dry, _ = task
    observations = previous.evaluate(task)
    by_key = {(r["draw"], r["frame"], r["path"]): r for r in observations}
    rows = []
    for draw in DRAWS:
        seed = noise_seed(config, draw)
        data = analyze(mix(dry, seed))
        times = data[0].times
        ref = condition.reference(times)
        for i in np.flatnonzero(prior.masks(times)["transition"]).tolist():
            a, b = (by_key.pop((draw, i, path)) for path in previous.PATHS)
            if a["seed"] != seed or b["seed"] != seed:
                raise ArithmeticError("Different noise realization")
            rows.append(dict(config=config, draw=draw, seed=seed, frame=i,
                             **measure(data, i, ref[i], a, b)))
    if by_key:
        raise ArithmeticError("Unmatched transition frames")
    return observations, rows


def check_panel(rows):
    expected = {(c, d, i) for c in CONFIGS for d in DRAWS for i in range(8, 14)}
    keys = {(r["config"], r["draw"], r["frame"]) for r in rows}
    if keys != expected or len(rows) != len(keys):
        raise ArithmeticError("Incomplete or duplicated transition frames")
    if Counter(r["group"] for r in rows) != dict(missing=3335, available=2393, gap=32):
        raise ArithmeticError("Unexpected 4.8.10 partition")


def counts(items, order):
    stages = Counter(r[f"stage_{order}"] for r in items)
    if sum(stages[k] for k in OUTCOMES) != len(items):
        raise ArithmeticError("Unknown stage")
    exclusive = sum(r["n_orders"] == 1 and r[f"stage_{order}"] == "available" for r in items)
    return dict(n=len(items), **{k: stages[k] for k in OUTCOMES}, exclusive=exclusive)


def summarize(rows):
    groups, by_frame, by_draw = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        for group in ("all", r["group"]):
            for frame in ("all", r["frame"]):
                groups[group, frame].append(r)
        by_frame[r["config"], r["frame"]].append(r)
        by_draw[r["draw"]].append(r)

    summary, barriers = [], []
    for (group, frame), items in groups.items():
        for order in BANKS:
            label = dict(group=group, frame=frame, order=order)
            summary.append(dict(**label, **counts(items, order)))
            if frame != "all" or group == "all":
                continue
            for stage in OUTCOMES:
                subset = [r for r in items if r[f"stage_{order}"] == stage]
                if not subset:
                    continue
                distances = [r[f"distance_{order}"] for r in subset if r[f"distance_{order}"] != ""]
                widths = [r[f"width_{order}"] for r in subset if r[f"width_{order}"] != ""]
                barriers.append(dict(**label, stage=stage, n=len(subset),
                                     base_final=sum(r["base_final"] for r in subset),
                                     d_final=sum(r["d_final"] for r in subset),
                                     distances=len(distances),
                                     median_distance=median(distances) if distances else "",
                                     median_min_bw=median(widths) if widths else ""))
    recurrence = []
    for (config, frame), items in sorted(by_frame.items()):
        missing = [r for r in items if r["group"] == "missing"]
        recurrence.append(dict(config=config, frame=frame, **counts(missing, "union"),
                               gaps=sum(r["group"] == "gap" for r in items),
                               covered=sum(r["group"] == "available" for r in items)))
    draws = [dict(draw=d, **counts([r for r in items if r["group"] == "missing"], "union"))
             for d, items in sorted(by_draw.items())]
    return dict(observations=rows, summary=summary, barriers=barriers, recurrence=recurrence, draws=draws)


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = previous.panel()
    observations, rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for old, new in pool.map(evaluate, tasks):
            observations.extend(old)
            rows.extend(new)
    replay_check(observations)
    check_panel(rows)
    tables = summarize(rows)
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
