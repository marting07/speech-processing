"""4.7.6: compare frozen Consensus misses with and without temporal recovery."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_formant_reassignment as prior
from scripts.audit_formant_highband import mixtures, panel
from scripts.benchmark_controlled_formants import digest, masks, write_csv
from signal_lab.formant_assignment import EPS, replay
from signal_lab.formant_consensus import ROLES, TERMS, compare, describe
from signal_lab.formant_costs import check, term_bank

MANIFEST = "fa12b28ad55a00718f69a89c91e6f94d043bff43ab501fbbf5046412397471db"
GROUPS = ("missed", "rescued")


def verify():
    prior.verify()
    manifest = ROOT/"docs/formant_reassignment_475.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.7.5 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen input: {name}")


def reproduce():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/"replay"
        prior.run(folder)
        for name in ("events", "reasons", "costs", "frames", "margins"):
            expected = ROOT/f"docs/formant_reassignment_{name}_475.csv"
            if digest(folder/f"{name}.csv") != digest(expected):
                raise ArithmeticError(f"4.7.5 replay mismatch: {name}")
        with (folder/"frames.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    indexed = {(int(r["config"]), int(r["frame"])): r for r in rows}
    if len(indexed) != len(rows) or len(rows) != 672:
        raise ArithmeticError("Incomplete 4.7.5 index")
    return indexed


def cohort(row):
    if row["event"] == "loss" and row["failure"] == "local_and_dp":
        return "missed"
    if row["event"] == "kept" and row["after_local"] == "0" and row["after_dp"] == "1":
        return "rescued"
    return None


def collect(indexed):
    frames, roles = [], []
    remaining = dict(indexed)
    for config, (condition, versions) in enumerate(panel(), 1):
        audio = next(x for cell, x in mixtures(*versions) if cell == prior.ENDPOINTS[1])
        fit, pools, path = replay(audio)
        bank = term_bank(audio, fit, pools)
        targets = condition.reference(fit.times)
        for i in np.flatnonzero(masks(fit.times)["steady"]):
            row = remaining.pop((config, i))
            group = cohort(row)
            if group is None:
                continue
            target = targets[i, 1]
            frame = pools[i]
            result = compare(frame, bank[i], path[i], target)
            check(frame.hz[result.local], fit.local[i])
            if (round(float(target), 6) != float(row["ref2"])
                    or round(float(fit.local[i, 1]), 6) != float(row["after_local2"])
                    or round(float(fit.measured[i, 1]), 6) != float(row["after_measured2"])
                    or (abs(fit.measured[i, 1]-target) <= 100) != (group == "rescued")
                    or (abs(fit.smoothed[i, 1]-target) <= 100) != (group == "rescued")):
                raise ArithmeticError("Frozen assignment changed")
            label = dict(config=config, frame=int(i), group=group,
                         local_control=int(row["local_control"]), ref2=float(target))
            detail, picks = describe(frame, result)
            frames.append(dict(**label, **detail, **{r["role"]+"_changed": r["changed"] for r in picks},
                               **dict(zip(TERMS, result.delta.sum(axis=0), strict=True))))
            roles.extend(dict(**label, **pick) for pick in picks)
    if remaining:
        raise ArithmeticError("Missing frames")
    return frames, roles


def summarize(frames, roles):
    totals, components, controls = [], [], []
    by_frame = {}
    for r in roles:
        key = r["config"], r["frame"], r["role"]
        if key in by_frame:
            raise ValueError("Repeated role")
        by_frame[key] = [r["alternative_"+t]-r["local_"+t] for t in TERMS]
    for scope, expected in (("all", (181, 154)), ("local", (175, 149))):
        config_means = {}
        for group, n in zip(GROUPS, expected, strict=True):
            rows = [r for r in frames if r["group"] == group and (scope == "all" or r["local_control"])]
            if len(rows) != n or len({(r["config"], r["frame"]) for r in rows}) != n:
                raise ArithmeticError("Cohort mismatch")
            label = dict(scope=scope, group=group)
            values = np.array([[by_frame[r["config"], r["frame"], k] for k in ROLES] for r in rows])
            joint = values.sum(axis=1)
            gap = np.array([r["gap"] for r in rows])
            check(joint, np.array([[r[t] for t in TERMS] for r in rows]))
            check(joint.sum(axis=1), gap)
            ids = np.array([r["config"] for r in rows])
            config_means[group] = {i: joint[ids == i].mean(axis=0) for i in sorted(set(ids))}
            leading = Counter(r["leader"] for r in rows)
            flags = ("F1_changed", "F2_changed", "F3_changed", "dp_same_f2", "dp_same_triple")
            totals.append(dict(**label, frames=n, configurations=len(set(ids)),
                               mean_gap=float(gap.mean()), median_gap=float(np.median(gap)),
                               tied_minima=int((gap <= EPS).sum()),
                               **{key: sum(r[key] for r in rows) for key in flags},
                               **{"leader_"+k: leading[k] for k in (*TERMS, "tie", "none")}))
            for k, role in enumerate((*ROLES, "total")):
                array = joint if role == "total" else values[:, k]
                for j, term in enumerate(TERMS):
                    x = array[:, j]
                    components.append(dict(**label, role=role, term=term, frames=n,
                                           mean=float(x.mean()), median=float(np.median(x)),
                                           positive=int((x > EPS).sum()), negative=int((x < -EPS).sum()),
                                           neutral=int((abs(x) <= EPS).sum()),
                                           exceeds_gap=int((x > gap+EPS).sum())))
        shared = set.intersection(*(set(c) for c in config_means.values()))
        for subset in ("available", "shared"):
            for group, means in config_means.items():
                ids = sorted(shared if subset == "shared" else means)
                avg = np.mean([means[i] for i in ids], axis=0) if ids else None
                controls.append(dict(scope=scope, subset=subset, group=group, configurations=len(ids),
                                     **{t: float(avg[j]) if ids else "" for j, t in enumerate(TERMS)},
                                     gap=float(avg.sum()) if ids else ""))
    return dict(summary=totals, components=components, configurations=controls, frames=frames, roles=roles)


def run(output):
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    verify()
    results = summarize(*collect(reproduce()))
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results.items():
        write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
