"""4.9.8: low-amplitude paired LPC audit with exact 4.9.7 prefix controls."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_ramp as ramp
from signal_lab.f3_zoom import CHECKPOINTS, SCALE, STRIDES, check_original, inspect

roots = ramp.prior
panel = roots.prior
archive = panel.previous.read
MANIFEST = "4073a6cd134e99d523ad356ed950d8d9d0668cfeb955d66b4222be13fd6ac9b5"


def verify():
    ramp.verify()
    manifest = ROOT/"docs/formant_ramp_497.sha256"
    digest = panel.context.width.prior.digest
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.9.7 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def levels(clean, noise, wet, dry):
    if not np.array_equal(clean+noise, wet):
        raise ArithmeticError("Not the original noise")
    # The original eight-step sweep now spans only one quarter of the amplitude.
    quarter = noise/4.
    return ramp.ramp(clean, quarter, clean+quarter, dry)


def evaluate(job):
    task, expected = job
    config, condition, source, _ = task
    clean = roots.attenuate(source)
    dry = roots.analyze(clean, False)
    rows, unions = [], []
    for draw in panel.benchmark.DRAWS:
        seed = panel.benchmark.noise_seed(config, draw)
        waves, noise = roots.paired_mix(source, seed)
        sweep = levels(clean, noise, waves["weak"], dry)
        ref = condition.reference(dry[0].times)
        for bank in panel.previous.VARIANTS:
            for i in range(8, 14):
                target = float(ref[i, 2])
                label = dict(config=config, draw=draw, seed=seed, bank=bank,
                             split=panel.split(condition), frame=i, target_hz=target)
                active = [bool(p.periodic[i]) for p, _ in sweep]
                series = [banks[bank][0][i] for _, banks in sweep]
                block = []
                for order in roots.lpc.ORDERS:
                    result, original = inspect([g[order] for g in series], active, target)
                    row = dict(**label, order=order, **result)
                    old = expected.pop(ramp.key(row))
                    if old["split"] != label["split"] or float(old["target_hz"]) != target:
                        raise ArithmeticError("Changed split or reference")
                    check_original(row, original, old, target)
                    block.append(row)
                common = int(all(r["fine_first"] is not None for r in block))
                rows.extend(dict(**r, common=common) for r in block)
                union = dict(**label, order="union")
                for k, group in enumerate(series):
                    state = roots.union(group, target, active[k])
                    if (state == "accepted") != any(r[f"state{k}"] == "accepted" for r in block):
                        raise ArithmeticError("Wrong multiorder coverage")
                    union[f"state{k}"] = state
                unions.append(union)
    if expected:
        raise ArithmeticError("Missing 4.9.7 trajectories")
    return rows, unions


def coverage(items, k):
    current = [r[f"state{k}"] == "accepted" for r in items]
    before = [r[f"state{max(0,k-1)}"] == "accepted" for r in items]
    paired = Counter(zip(before, current, strict=True))
    uninterrupted = sum(all(r[f"state{j}"] == "accepted" for j in range(k+1)) for r in items)
    return dict(step=k, amplitude=k/SCALE, n=len(items), accepted=sum(current),
                losses=paired[True, False], gains=paired[False, True],
                net_loss=sum(before)-sum(current), always_available=uninterrupted)


def agreement(items, k, left, right):
    def link(r):
        return r[f"{left}_{right}{k}"]
    counts = Counter(map(link, items))
    both = [r for r in items if link(r) in ("same", "different")]
    changed = [r for r in both if r[f"{left}_cross{k}"] != r[f"{right}_cross{k}"]]
    return dict(step=k, amplitude=k/SCALE, finer=left, coarser=right, n=len(items),
                same=counts["same"], different=counts["different"], neither=counts["neither"],
                no_anchor=counts["no_anchor"], finer_only=counts["first_only"],
                coarser_only=counts["second_only"], changed=len(changed),
                changed_same_end=sum(link(r) == "same" for r in changed),
                prior_ambiguous=sum(r[f"{right}_step{k}"] == "ambiguous" for r in items),
                resolved=sum(link(r) == "first_only" and r[f"{right}_step{k}"] == "ambiguous"
                             for r in items),
                introduced=sum(link(r) == "second_only" and r[f"{left}_step{k}"] == "ambiguous"
                               for r in items))


def summarize(rows, unions):
    groups, configurations = defaultdict(list), defaultdict(list)
    for r in (*rows, *unions):
        key = r["split"], r["bank"], r["order"]
        groups[(*key, "panel")].append(r)
        if r.get("common"):
            groups[(*key, "common")].append(r)
        if r["order"] == "union":
            configurations[r["split"], r["bank"], r["config"]].append(r)
    curves, summary, matches, configs = [], [], [], []
    for (split, bank, order, cohort), items in groups.items():
        label = dict(split=split, bank=bank, order=order, cohort=cohort)
        for k in ramp.INDICES:
            detail = ramp.progress(items, k) if order != "union" else {}
            curves.append(dict(**label, **coverage(items, k), **detail))
        if order == "union":
            continue
        for mode in STRIDES:
            summary.append(dict(**label, mode=mode, **ramp.totals(items, mode)))
        for k in CHECKPOINTS:
            for a, b in (("fine", "original"), ("middle", "original"), ("fine", "middle")):
                matches.append(dict(**label, **agreement(items, k, a, b)))
    for (split, bank, config), items in configurations.items():
        for k in ramp.INDICES:
            configs.append(dict(split=split, bank=bank, config=config, **coverage(items, k)))
    return dict(paths=rows, curves=curves, summary=summary, agreement=matches, configs=configs)


def validate(tables):
    if len(tables["paths"]) != 23040:
        raise ArithmeticError("Wrong number of trajectories")
    old = {(r["split"], r["bank"], r["order"], r["cohort"], int(r["step"])*4): r
           for r in archive("formant_ramp_curves_497.csv")
           if r["selector"] == "both" and int(r["step"]) <= 2}
    for r in tables["curves"]:
        if r["step"] in (0, *CHECKPOINTS):
            expected = old.pop((r["split"], r["bank"], str(r["order"]), r["cohort"], r["step"]))
            if any(str(r[k]) != expected[k] for k in ("n", "amplitude", "accepted")):
                raise ArithmeticError("4.9.7 coverage changed")
    if old:
        raise ArithmeticError("Missing 4.9.7 checkpoints")


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in panel.benchmark.previous.baseline.panel() if t[1].entry_db == 0]
    panel.check_panel(tasks)
    historical = defaultdict(dict)
    for r in archive("formant_ramp_paths_497.csv"):
        records = historical[int(r["config"])]
        key = ramp.key(r)
        if key in records:
            raise ArithmeticError("Duplicate archived key")
        records[key] = r
    jobs = [(task, historical.pop(task[0])) for task in tasks]
    if historical:
        raise ArithmeticError("Unmatched configurations")
    rows, unions = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for block, coverage_rows in pool.map(evaluate, jobs):
            rows.extend(block)
            unions.extend(coverage_rows)
    tables = summarize(rows, unions)
    validate(tables)
    verify()
    output.mkdir(mode=0o700)
    for name, records in tables.items():
        panel.context.width.prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
