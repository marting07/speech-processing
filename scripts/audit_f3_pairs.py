"""4.8.12: paired F3 geometry on the frozen /i/ noise panel."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_supply as previous
from signal_lab.burg_geometry import extract
from signal_lab.f3_noise import DRAWS, mix, noise_seed
from signal_lab.f3_pairs import MATCHES, MOVEMENT, ORDERS, measure

prior = previous.prior
MANIFEST = "676ac510de9f03c6f52ef0895cf3b687786d322207eeae64f7cd66740b44f1e0"
FACTORS = ("onset", "length_ratio", "pitch", "width_ratio", "entry_db")


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_supply_4811.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.11 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def evaluate(task):
    config, condition, dry, _ = task
    old, supply = previous.evaluate(task)
    clean = extract(dry)
    ref = condition.reference(clean.times)
    by_draw = defaultdict(list)
    for row in supply:
        by_draw[row["draw"]].append(row)
    pairs = []
    for draw in DRAWS:
        seed = noise_seed(config, draw)
        noisy = extract(mix(dry, seed))
        if not np.array_equal(noisy.times, clean.times):
            raise ArithmeticError("Analysis grid mismatch")
        for row in by_draw[draw]:
            if seed != row["seed"] or ref[row["frame"], 2] != row["f3_ref"]:
                raise ArithmeticError("Mismatched source or mixture")
            pairs.extend(measure(clean, noisy, row))
    return old, supply, pairs


def replay(old, supply):
    previous.replay_check(old)
    previous.check_panel(supply)
    tables = previous.summarize(supply)
    for name, rows in tables.items():
        expected = previous.previous.read(f"formant_supply_{name}_4811.csv")
        for row, frozen in zip(rows, expected, strict=True):
            if {k: str(v) for k, v in row.items()} != frozen:
                raise ArithmeticError(f"4.8.11 mismatch: {name}")
    return tables["recurrence"]


def positions(recurrence, conditions):
    rows = []
    for r in recurrence:
        config = r["config"]
        factors = {k: getattr(conditions[config], k) for k in FACTORS}
        rows.append(dict(config=config, frame=r["frame"], **factors,
                         absent=r["absent"], control=r["covered"], recurrent=int(r["absent"] >= 10)))
    return rows


def factors(positions):
    groups = defaultdict(list)
    for r in positions:
        for k in (*FACTORS, "frame"):
            groups[k, r[k]].append(r)
    return [dict(factor=k, value=value, positions=len(items), observations=len(items)*len(DRAWS),
                 recurrent=sum(r["recurrent"] for r in items),
                 absent=sum(r["absent"] for r in items), control=sum(r["control"] for r in items))
            for (k, value), items in sorted(groups.items())]


def aggregate(items):
    if sorted(r["order"] for r in items) != list(ORDERS):
        raise ArithmeticError("Missing or duplicated order")
    return dict(fewer=sum(r["topology"] == "fewer" for r in items),
                matched=sum(r["match"] == "paired" for r in items),
                agree=sum(r["agree"] for r in items),
                paired_no_drop=sum(r["match"] == "paired" and r["topology"] != "fewer" for r in items),
                agree_no_drop=sum(r["agree"] and r["topology"] != "fewer" for r in items))


def metrics(items):
    matches = [r for r in items if r["match"] == "paired"]
    counts = Counter(r["match"] for r in items)
    return dict(n=len(items), **{k: counts[k] for k in MATCHES},
                removed=sum(max(0, r["clean_pairs"]-r["noisy_pairs"]) for r in items),
                added=sum(max(0, r["noisy_pairs"]-r["clean_pairs"]) for r in items),
                agree=sum(r["agree"] for r in items),
                complex_paired=sum(r["complex_match"] == "paired" for r in items),
                different=sum(r["complex_match"] == "paired" and not r["agree"] for r in matches),
                outside=sum(r["outside"] for r in matches),
                wide=sum(r["wide"] for r in matches),
                up=sum(r["delta_hz"] > 0 for r in matches),
                moved_gt100=sum(r["abs_hz"] > 100 for r in matches),
                **{"median_"+k: median(r[k] for r in matches) if matches else "" for k in MOVEMENT})


def summarize(pairs, position_rows):
    flags = {(p["config"], p["frame"]): p["recurrent"] for p in position_rows}
    if len(flags) != 288 or sum(flags.values()) != 59:
        raise ArithmeticError("Unexpected recurrence cohort")
    groups, observations = defaultdict(list), defaultdict(list)
    for r in pairs:
        c, i = r["config"], r["frame"]
        r["recurrent"] = flags[c, i]
        observations[c, i, r["draw"]].append(r)
        for subset in ("all", "recurrent" if r["recurrent"] else "other"):
            for level in ("all", r["topology"]):
                groups[r["group"], subset, r["order"], level].append(r)
    frames = []
    for (config, frame, draw), items in observations.items():
        if len({r["group"] for r in items}) != 1:
            raise ArithmeticError("Inconsistent observation")
        frames.append(dict(config=config, frame=frame, draw=draw, group=items[0]["group"],
                           recurrent=flags[config, frame], **aggregate(items)))
    if Counter(r["group"] for r in frames) != dict(absent=2043, control=2393):
        raise ArithmeticError("Changed case or control cohort")
    stats = [dict(group=g, subset=s, order=p, topology=t, **metrics(items))
             for (g, s, p, t), items in sorted(groups.items())]
    return dict(pairs=pairs, frames=frames, summary=stats,
                positions=position_rows, factors=factors(position_rows))


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = previous.previous.panel()
    conditions = {config: condition for config, condition, _, _ in tasks}
    old, supply, pairs = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for a, b, c in pool.map(evaluate, tasks):
            old.extend(a)
            supply.extend(b)
            pairs.extend(c)
    recurrence = replay(old, supply)
    tables = summarize(pairs, positions(recurrence, conditions))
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
