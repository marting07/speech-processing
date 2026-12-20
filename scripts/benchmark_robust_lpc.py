"""4.9: paired development benchmark of four experimental LPC banks."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_entry as previous
from signal_lab.f3_entry import LEVELS, paired_mix
from signal_lab.f3_noise import DRAWS, noise_seed
from signal_lab.formant_bottlenecks import observations
from signal_lab.robust_lpc import BANKS, ORDERS, SELECTORS, infer

prior = previous.prior
MANIFEST = "bd6c1f5a0ee8ad218dbc211f1a6cc1fb7b46615c854a2fca45d6cd0f0684f33c"
SUPPLY = ("detected", "available", "viable")
STAGES = ("local_f3", "dp_f3", "final_f3", "final_joint", "recovered", "lost", "without")
METRICS = (*SUPPLY, *STAGES, "wrong", "miss_available", "final_f1", "final_f2")
PRIMARY = ("final_f3", "final_joint")


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_entry_4813.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.13 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def score(result, selector, i, ref):
    frame = result.pools[i]
    values = observations(frame, result.paths[selector], i)
    detected = int(frame is not None)
    if not np.isfinite(ref).all() or np.isfinite(values).any() != bool(detected):
        raise ArithmeticError("Invalid evaluation frame")
    triples = frame.hz[frame.triples] if detected else np.empty((0, 3))
    near = abs(triples-ref) <= 100
    available = int(near[:, 2].any())
    viable = int(near.all(axis=1).any())
    hits = abs(values-ref) <= 100
    local, dp, final = map(int, hits[:, 2])
    if (local or dp) and not available:
        raise ArithmeticError("Selected absent F3")
    return dict(detected=detected, available=available, viable=viable, local_f3=local,
                dp_f3=dp, final_f3=final, final_joint=int(hits[2].all()),
                recovered=(1-local)*final, lost=local*(1-final), without=(1-available)*final,
                wrong=detected-local, miss_available=available-local,
                final_f1=int(hits[2, 0]), final_f2=int(hits[2, 1]))


def evaluate(task):
    config, condition, source, _ = task
    if condition.entry_db != 0 or condition.vowel != "i":
        raise ValueError("Unexpected source")
    frames, diagnostics = [], []
    for draw in DRAWS:
        seed = noise_seed(config, draw)
        waves, _ = paired_mix(source, seed)
        for level in LEVELS:
            times, banks, strength = infer(waves[level])
            indices = np.flatnonzero(prior.masks(times)["transition"]).tolist()
            if indices != list(range(8, 14)):
                raise ArithmeticError("Transition grid mismatch")
            ref = condition.reference(times)
            label = dict(config=config, draw=draw, seed=seed, level=level)
            diagnostics.append(dict(**label, active=len(strength), full=int((strength == .8).sum()),
                                    reduced=int(((strength > 0) & (strength < .8)).sum()),
                                    fallback=int((strength == 0).sum()),
                                    **{k: banks[k].unresolved for k in BANKS}))
            for i in indices:
                for selector in SELECTORS:
                    for name in BANKS:
                        frames.append(dict(**label, frame=i, selector=selector, bank=name,
                                           **score(banks[name], selector, i, ref[i])))
    return frames, diagnostics


def key(row):
    return tuple(row[k] for k in ("config", "draw", "frame", "level", "selector"))


def check_reference(rows):
    expected = {}
    for r in previous.baseline.read("formant_entry_frames_4813.csv"):
        for level in LEVELS:
            for selector, prefix in zip(SELECTORS, ("base", "d"), strict=True):
                base = f"{level}_{prefix}_"
                index = (int(r["config"]), int(r["draw"]), int(r["frame"]), level, selector)
                expected[index] = dict(seed=int(r["seed"]),
                                       **{k: int(r[level+"_"+k]) for k in SUPPLY},
                                       **{k: int(r[base+k]) for k in STAGES})
    if len(expected) != 11520:
        raise ArithmeticError("Incomplete reference")
    controls = {}
    seen = set()
    for r in rows:
        index = key(r)
        identifier = (*index, r["bank"])
        if identifier in seen or index not in expected or r["bank"] not in BANKS:
            raise ArithmeticError("Unexpected or repeated observation")
        seen.add(identifier)
        if r["seed"] != expected[index]["seed"]:
            raise ArithmeticError("Changed noise draw")
        if r["bank"] == "Burg":
            if any(r[k] != v for k, v in expected[index].items()):
                raise ArithmeticError(f"Frozen result mismatch: {index}")
            controls[index] = r
    if len(seen) != len(expected)*len(BANKS):
        raise ArithmeticError("Incomplete design")
    return controls


def summarize(rows, controls):
    groups = defaultdict(list)
    for r in rows:
        for factor in ("all", "frame", "config", "draw"):
            groups[r["level"], r["selector"], r["bank"], factor, r.get(factor, "all")].append(r)
    summary = []
    for (level, selector, name, factor, value), items in groups.items():
        control = [controls[key(r)] for r in items]
        for metric in METRICS if factor == "all" else (*SUPPLY, *PRIMARY):
            base = sum(r[metric] for r in control)
            hits = sum(r[metric] for r in items)
            gain = sum(r[metric] > old[metric] for r, old in zip(items, control, strict=True))
            loss = sum(r[metric] < old[metric] for r, old in zip(items, control, strict=True))
            if gain-loss != hits-base:
                raise ArithmeticError("Paired count mismatch")
            summary.append(dict(level=level, selector=selector, bank=name, factor=factor,
                                value=value, metric=metric, n=len(items), control=base,
                                count=hits, gain=gain, loss=loss, net=hits-base))
    return summary


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in previous.baseline.panel() if t[1].entry_db == 0]
    rows, diagnostics = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for records, checks in pool.map(evaluate, tasks):
            rows.extend(records)
            diagnostics.extend(checks)
    controls = check_reference(rows)
    summary = summarize(rows, controls)
    verify()
    output.mkdir(mode=0o700)
    for name, table in (("frames", rows), ("summary", summary), ("diagnostics", diagnostics)):
        prior.write_csv(output/f"{name}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
