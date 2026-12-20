"""4.8.10: paired new-noise draws on the fixed /i/ development panel."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_competition as previous
from signal_lab.f3_noise import CONFIGS, DRAWS, STAGES, measure, mix, noise_seed

prior = previous.prior
read = previous.previous.previous.read
PATHS = ("4.5", "D")
MANIFEST = "e116cfd217b3531618013ccea651596963b0f63117a86158854fb61636f4a93a"
OUTCOMES = tuple(stage+"_"+role for stage in STAGES for role in ("f3", "joint"))


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_f3_489.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.9 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def panel():
    replay = [], [], [], []
    cases, sources = [], {}
    for j, (condition, level, audio) in enumerate(prior.stimuli()):
        if condition.vowel != "i":
            continue
        config = j//len(prior.SNR)+1
        if level is None:
            sources[config] = condition, audio
        elif level == 10:
            source, dry = sources[config]
            if source != condition:
                raise ArithmeticError("Mismatched dry source")
            previous.score(config, condition, previous.infer(dry, audio), replay, cases)
    if list(sources) != list(CONFIGS):
        raise ArithmeticError("Missing /i/ configurations")
    frames, roles, pairs, original = replay
    previous.previous.check_panel(original, frames, roles, pairs)
    previous.verify_replay(frames, roles, pairs)
    counts, metrics = previous.summarize(cases)
    tables = dict(cases=cases, counts=counts, metrics=metrics, shared=previous.same_pairs(cases))
    for name, rows in tables.items():
        for row, expected in zip(rows, read(f"formant_f3_{name}_489.csv"), strict=True):
            if {k: str(v) for k, v in row.items()} != expected:
                raise ArithmeticError(f"4.8.9 mismatch: {name}")
    return [(config, condition, dry, {(r["frame"], r["path"]): r for r in cases
                                     if r["config"] == config})
            for config, (condition, dry) in sources.items()]


def evaluate(task):
    config, condition, dry, anchors = task
    rows = []
    dry.flags.writeable = False
    for draw in DRAWS:
        seed = noise_seed(config, draw)
        audio = mix(dry, seed)
        peak = float(abs(audio).max())
        data = previous.infer(dry, audio)
        times = data[0]
        ref = condition.reference(times)
        indices = np.flatnonzero(prior.masks(times)["transition"]).tolist()
        if indices != list(range(8, 14)):
            raise ArithmeticError("Changed transition frames")
        for i in indices:
            for path in PATHS:
                obs = measure(data, ref[i], i, path, anchors.get((i, path)))
                rows.append(dict(config=config, draw=draw, seed=seed, peak=peak, frame=i, path=path, **obs))
    return rows


def totals(items):
    fields = ("detected", "available", "viable", *OUTCOMES, "wrong", "case",
              "near", "reassigned", "flip", "fixed_flip")
    sums = {k: sum(r[k] or 0 for r in items) for k in fields}
    return dict(n=len(items), **sums,
                near_case=sum(r["case"] and r["near"] == 1 for r in items),
                f3_cheaper=sum(r["case"] and r["f3_gap"] > 1e-8 for r in items),
                flip_reassigned=sum(r["flip"] == r["reassigned"] == 1 for r in items),
                wrong_available=sum(r["wrong"] and r["available"] for r in items))


def cohorts(row):
    yield "all"
    origin = row["origin"]
    yield origin
    if origin not in ("other", "control"):
        yield "errors"
        yield "original_flip" if row["original_flip"] else "original_no_flip"
        if origin != "reassigned":
            yield "non_reassigned"


def summarize(rows):
    frames, groups, draws = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        frames[r["path"], r["config"], r["frame"]].append(r)
        draws[r["path"], r["draw"]].append(r)
        for group in cohorts(r):
            groups[r["path"], group].append(r)
    detail = []
    for (path, config, frame), items in sorted(frames.items()):
        if sorted(r["draw"] for r in items) != list(DRAWS):
            raise ArithmeticError("Incomplete paired draws")
        first = items[0]
        detail.append(dict(path=path, config=config, frame=frame, origin=first["origin"],
                           original_flip=first["original_flip"], **totals(items)))
    summary = []
    for (path, group), items in sorted(groups.items()):
        subset = [r for r in detail if r["path"] == path and group in cohorts(r)]
        thresholds = {k+"_half": sum(r[k] >= 10 for r in subset)
                      for k in ("viable", "wrong", "case", "near", "flip", "fixed_flip", "reassigned")}
        summary.append(dict(path=path, group=group, frames=len(subset), **totals(items), **thresholds))
    per_draw = [dict(path=path, draw=draw, **totals(items))
                for (path, draw), items in sorted(draws.items())]
    return detail, summary, per_draw


def paired(rows):
    counts = defaultdict(int)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if ((a["path"], b["path"]) != PATHS or any(a[k] != b[k] for k in
                ("config", "draw", "frame", "seed", "detected", "available", "viable"))):
            raise ArithmeticError("Mismatched method pair")
        for k in OUTCOMES:
            counts[k, a[k], b[k]] += 1
    return [dict(outcome=k, both=counts[k, 1, 1], gain=counts[k, 0, 1],
                 loss=counts[k, 1, 0], neither=counts[k, 0, 0]) for k in OUTCOMES]


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = panel()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(evaluate, tasks) for r in batch]
    if len(rows) != 11520 or len({r["seed"] for r in rows}) != 960:
        raise ArithmeticError("Incomplete noise panel")
    detail, summary, draws = summarize(rows)
    comparisons = paired(rows)
    verify()
    output.mkdir(mode=0o700)
    for name, data in (("observations", rows), ("frames", detail), ("summary", summary),
                       ("draws", draws), ("paired", comparisons)):
        prior.write_csv(output/f"{name}.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
