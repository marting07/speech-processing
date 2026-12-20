"""4.10.3: paired mask totals and additive temporal effects, checked against 4.10.2."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_temporal as audit
from scripts.summarize_f3_kalman import KEYS, groups
from signal_lab.f3_temporal import BLOCKS, MASKS, STAGES, contributions


def read(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def checked(old, new):
    if new is None or any(new[k] != old[k] for k in audit.KEY):
        raise ValueError("Missing, duplicate or misaligned receiver")
    grid = np.array([float(new[k]) for k in audit.VALUES]).reshape(8, 4)
    own = 0 if old["bank"] == "Burg" else 7
    if (not np.isfinite(grid).all() or not np.isin(grid[:, 3], [0, 1]).all()
            or grid[own, 2] != float(old["common_error"])
            or grid[7-own, 2] != float(old["swapped_error"])
            or not np.array_equal(grid[:4, 0], grid[4:, 0])):
        raise ArithmeticError("Invalid mask outcomes")
    for m in MASKS:
        expected = float(old["dp_error"]) if grid[m, 3] else grid[m, 1]
        if grid[m, 2] != expected:
            raise ArithmeticError("Different joint guard")
    return grid


def collect(rows):
    archive = read(audit.DOCS/"formant_kalman_frames_4102.csv")
    tables = defaultdict(list)
    for b, e in zip(archive, archive, strict=True):
        if b["shared_past"] == "":
            continue
        grid = np.stack([checked(old, next(rows, None)) for old in (b, e)])
        for old in (b, e):
            old.update(dp=int(old["dp"]), final=int(old["final"]))
        for key in groups(b, e):
            tables[key].append(grid)
    if next(rows, None) is not None:
        raise ValueError("Unexpected rows after the shared panel")
    return tables


def summaries(key, values, ref):
    label = dict(zip(KEYS, key, strict=True))
    n = len(values)
    if not n or n != int(ref["shared"]):
        raise ArithmeticError("Wrong shared denominator")
    errors = np.asarray(values)
    hits = abs(errors[..., :3]) <= 100.
    counts = hits.sum(axis=0)
    endpoints = counts[:, [0, 7], 2].ravel()
    if list(endpoints) != [int(ref[k]) for k in ("b_common", "b_swap", "e_swap", "e_common")]:
        raise ArithmeticError("4.10.2 common interval mismatch")
    means = errors.mean(axis=0)
    mae = abs(errors[..., :3]).mean(axis=0)
    masks, effects = [], []
    for j, bank in enumerate(audit.frozen.BANKS):
        for m in MASKS:
            row = dict(**label, receiver=bank, n=n, mask=m, fallback=int(errors[:, j, m, 3].sum()))
            for s, stage in enumerate(STAGES):
                row[stage] = counts[j, m, s]
                row[stage+"_bias"] = means[j, m, s]
                row[stage+"_mae"] = mae[j, m, s]
            masks.append(row)
        for s, stage in enumerate(STAGES):
            old, new = hits[:, j, 0, s], hits[:, j, 7, s]
            row = dict(**label, receiver=bank, n=n, stage=stage,
                       gain=int((~old & new).sum()), loss=int((old & ~new).sum()))
            for metric, vector in (("hits", counts[j, :, s]), ("bias", means[j, :, s]),
                                   ("mae", mae[j, :, s])):
                row[metric+"_delta"] = vector[7]-vector[0]
                for block, effect in zip(BLOCKS, contributions(vector), strict=True):
                    row[metric+"_"+block] = effect
            if row["hits_delta"] != row["gain"]-row["loss"]:
                raise ArithmeticError("Unbalanced gains and losses")
            effects.append(row)
    paired = dict(**label, n=n, widths=float(ref["widths"]))
    for stage in STAGES:
        for block in BLOCKS:
            paired[stage+"_"+block] = sum(r["hits_"+block] for r in effects if r["stage"] == stage)/2
    for block in BLOCKS:
        paired["reverse_change_"+block] = paired["backward_"+block]-paired["forward_"+block]
    total = sum(paired["final_"+block] for block in BLOCKS)
    if paired["forward_future"] != 0 or abs(total-paired["widths"]) > 1e-8:
        raise ArithmeticError("Temporal effects do not reconcile with 4.10.2")
    return masks, effects, paired


def run(folder):
    audit.verify()
    tables = collect(read(folder/"frames.csv"))
    results = {"masks": [], "effects": [], "paired": []}
    for ref in read(audit.DOCS/"formant_kalman_paired_4102.csv"):
        key = tuple(ref[k] for k in KEYS)
        masks, effects, paired = summaries(key, tables.pop(key), ref)
        results["masks"].extend(masks)
        results["effects"].extend(effects)
        results["paired"].append(paired)
    if tables or len(results["paired"]) != 1391:
        raise ArithmeticError("Missing or extra comparison groups")
    for name, rows in results.items():
        audit.frozen.benchmark.baseline.prior.write_csv(folder/f"{name}.csv", rows)
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
