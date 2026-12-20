"""4.11: paired adaptive Kalman evaluation on the unchanged 4.10 development panel."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_temporal as previous
from signal_lab.f3_kalman import BANKS, CENTERS, infer
from signal_lab.innovation_kalman import POLICIES, track
from signal_lab.smoothing_context import widths

benchmark = previous.frozen.benchmark
MANIFEST = "979cbb258ffd6ba55109957e521d18fa95287b958ba6af30b341a8604d01ca62"
ROLES = ("f1", "f2", "f3")
REGIONS = {"all": slice(None), "8-10": slice(0, 3), "11-13": slice(3, 6)}
KEYS = ("split", "level", "step", "selector", "bank", "onset", "region", "config")


def verify():
    previous.verify()
    digest = benchmark.baseline.prior.digest
    manifest = ROOT/"docs/formant_temporal_4103.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.10.3 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def evaluate(task):
    config, condition, source, _ = task
    split = benchmark.zoom.panel.split(condition)
    groups = defaultdict(list)
    checks = []
    for draw, seed, level, step, wave in benchmark.signals(config, source):
        times, models = infer(wave)
        if any(m.unresolved for m in models.values()):
            raise ArithmeticError("Unexpected unresolved polynomial")
        paths = {}
        for selector in benchmark.SELECTORS:
            for bank, model in models.items():
                path = model.paths[selector]
                result = track(path.measured, widths(path, model.pools))
                if not np.array_equal(result.final[0], path.final, equal_nan=True):
                    raise ArithmeticError("Fixed smoother differs from frozen trajectory")
                paths[selector, bank] = result

        target = condition.reference(times)[CENTERS, :]
        if not np.isfinite(target).all():
            raise ArithmeticError("Invalid reference")
        for (selector, bank), result in paths.items():
            y = result.final[:, CENTERS, :]
            errors = abs(y-target)
            key = split, level, step, selector, bank, condition.onset, config
            groups[key].append((y, errors, result.fallback[:, CENTERS]))
            for i, err in zip(CENTERS, errors[0], strict=True):
                detected = np.isfinite(err).all()
                checks.append((config, split, draw, seed, level, step, i, selector, bank,
                               int(detected), *(err if detected else ("",)*3)))
    return groups, checks


def reference():
    fields = (*previous.frozen.FIELDS, "detected", *benchmark.ERRORS)
    expected = set()
    for r in previous.frozen.previous.read("frames"):
        if r["bank"] in BANKS:
            expected.add(tuple(r[k] for k in fields))
    if len(expected) != 70272:
        raise ArithmeticError("Incomplete reference")
    return expected


def metrics(items, region):
    """Keep draw and frame axes separate: no jump across signals or missing frames."""
    section = REGIONS[region]
    y, errors, fallback = (np.stack(values, axis=1)[:, :, section]
                           for values in zip(*items, strict=True))
    valid = np.isfinite(y).all(axis=-1)
    if not (valid == valid[0]).all() or not (np.isfinite(y) == valid[..., None]).all():
        raise ArithmeticError("Detection mask changed")
    detected = int(valid[0].sum())
    adjacent = valid[:, :, 1:] & valid[:, :, :-1]
    jumps = (abs(np.diff(y, axis=2)) > 350) & adjacent[..., None]
    hits = errors <= 100
    joint = hits.all(axis=-1)
    rows = []
    for k, policy in enumerate(POLICIES):
        row = dict(policy=policy, n=valid[0].size, detected=detected,
                   fallback=int(fallback[k].sum()), adjacent=int(adjacent[k].sum()),
                   jumps=int(jumps[k].sum()))
        for j, role in enumerate(ROLES):
            row[role] = int(hits[k, ..., j].sum())
            row["mae_"+role] = float(errors[k, ..., j][valid[k]].mean()) if detected else ""
            row["jumps_"+role] = int(jumps[k, ..., j].sum())
        for name, status in (("f3", hits[..., 2]), ("joint", joint)):
            row[name] = int(status[k].sum())
            row[name+"_gain"] = int((status[k] & ~status[0]).sum())
            row[name+"_loss"] = int((~status[k] & status[0]).sum())
            row[name+"_delta"] = row[name+"_gain"]-row[name+"_loss"]
            if row[name+"_delta"] != row[name]-int(status[0].sum()):
                raise ArithmeticError("Unbalanced paired hits")
        rows.append(row)
    return rows


def failures(row, fixed, strict):
    reasons = [k for k in ("f3", "joint") if row[k+"_delta"] < int(strict)]
    if row["detected"] != fixed["detected"]:
        reasons.append("detection")
    if row["jumps"] > fixed["jumps"]:
        reasons.append("jumps")
    for role in ROLES:
        k = "mae_"+role
        if not row["detected"] or row[k] > fixed[k]:
            reasons.append(k)
    return reasons


def summarize(groups):
    combined = defaultdict(list)
    for (split, level, step, selector, bank, onset, config), items in groups.items():
        if len(items) != (20 if step else 1):
            raise ArithmeticError("Incomplete configuration")
        for kind, idx in ((onset, config), (onset, "all"), ("all", "all")):
            combined[split, level, step, selector, bank, kind, idx].extend(items)
    tables = {"summary": [], "configs": [], "acceptance": []}
    decisions = defaultdict(list)
    for key, items in combined.items():
        split, level, step, selector, bank, onset, config = key
        for region in REGIONS if config == "all" else ("all",):
            label = dict(zip(KEYS, (*key[:-1], region, config), strict=True))
            rows = metrics(items, region)
            table = "summary" if config == "all" else "configs"
            tables[table].extend(dict(**label, **r) for r in rows)
            if onset == region == "all":
                for row in rows[1:]:
                    reasons = failures(row, rows[0], level == "weak" and step == 1)
                    decisions[split, bank, selector, row["policy"]].append(
                        (level, step, "+".join(reasons)))
    for (split, bank, selector, policy), tests in decisions.items():
        if {(x, y) for x, y, _ in tests} != set(benchmark.LEVELS) or len(tests) != 8:
            raise ArithmeticError("Missing acceptance conditions")
        failed = [f"{x}:{y}:{why}" for x, y, why in tests if why]
        tables["acceptance"].append(dict(split=split, bank=bank, selector=selector,
                                          policy=policy, passed=int(not failed),
                                          failed=len(failed), reasons=" ".join(failed)))
    return tables


def run(output, workers):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    tasks = [t for t in benchmark.baseline.previous.baseline.panel() if t[1].entry_db == 0]
    benchmark.zoom.panel.check_panel(tasks)
    expected = reference()
    groups = {}
    output.mkdir(mode=0o700)
    with ProcessPoolExecutor(workers) as pool:
        for j, (batch, checks) in enumerate(pool.map(evaluate, tasks), 1):
            for check in checks:
                key = tuple(map(str, check))
                if key not in expected:
                    raise ArithmeticError(f"4.10 mismatch at {key[:9]}")
                expected.remove(key)
            groups.update(batch)
            print(f"{j}/{len(tasks)} configurations", flush=True)
    if expected or len(groups) != 768:
        raise ArithmeticError("Incomplete replay")
    tables = summarize(groups)
    verify()
    for name, records in tables.items():
        benchmark.baseline.prior.write_csv(output/f"{name}.csv", records)
        print(name, len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
