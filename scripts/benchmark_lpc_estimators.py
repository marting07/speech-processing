"""4.10: paired synthetic comparison of robust LPC banks through frozen 4.5 and D."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_zoom as zoom
from scripts import benchmark_robust_lpc as baseline
from signal_lab.f3_entry import attenuate, paired_mix
from signal_lab.lpc_estimators import BANKS, CONTROLS, VARIANTS, infer
from signal_lab.robust_lpc import SELECTORS

MANIFEST = "4483d0a5af296f99c0ac844e507f6070c62c3df2a9af12252ee51b7ddd01cb2d"
LEVELS = (("weak", 0), ("zero", 0), *(("weak", k) for k in range(1, 5)),
          ("weak", 32), ("zero", 32))
METRICS = ("detected", "available", "viable", "local_f3", "dp_f3",
           "final_f1", "final_f2", "final_f3", "final_joint")
ERRORS = ("error_f1", "error_f2", "error_f3")
PRIMARY = ("available", "final_f3", "final_joint")
FIELDS = (*METRICS, *ERRORS)
KEY = ("config", "draw", "seed", "level", "frame", "selector", "bank")


def verify():
    zoom.verify()
    manifest = ROOT/"docs/formant_zoom_498.sha256"
    if baseline.prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.9.8 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if baseline.prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def signals(config, source):
    weak = attenuate(source)
    yield 0, 0, "weak", 0, weak
    yield 0, 0, "zero", 0, source
    for draw in baseline.DRAWS:
        seed = baseline.noise_seed(config, draw)
        waves, noise = paired_mix(source, seed)
        if not np.array_equal(weak+noise, waves["weak"]):
            raise ArithmeticError("Changed weak mixture")
        for k in range(1, 5):
            yield draw, seed, "weak", k, weak+(k/32)*noise
        for level in ("weak", "zero"):
            yield draw, seed, level, 32, waves[level]


def evaluate(task):
    config, condition, source, _ = task
    split = zoom.panel.split(condition)
    rows, checks, diagnostics = [], [], []
    for draw, seed, level, k, wave in signals(config, source):
        times, models = infer(wave)
        grid = np.flatnonzero(baseline.prior.masks(times)["transition"]).tolist()
        if grid != list(range(8, 14)) or tuple(models) != BANKS:
            raise ArithmeticError("Different bank or frame grid")
        ref = condition.reference(times)
        for bank, model in models.items():
            diagnostics.append((config, split, draw, level, k, bank, model.unresolved))
        for i in grid:
            for selector in SELECTORS:
                for bank, model in models.items():
                    metrics = baseline.score(model, selector, i, ref[i])
                    if k == 32 and bank in CONTROLS:
                        checks.append(dict(config=config, draw=draw, seed=seed, level=level,
                                           frame=i, selector=selector, bank=bank, **metrics))
                    final = model.paths[selector].final[i]
                    errors = tuple(abs(final-ref[i])) if metrics["detected"] else (None,)*3
                    if metrics["detected"] and not np.isfinite(errors).all():
                        raise ArithmeticError("Nonfinite final formant")
                    rows.append((config, split, draw, seed, level, k, i, selector, bank,
                                 *(metrics[name] for name in METRICS), *errors))
    return rows, checks, diagnostics


def reference():
    return {tuple(r[k] for k in KEY): r for r in zoom.archive("formant_robust_frames_49.csv")
            if r["bank"] in CONTROLS}


def validate(checks, expected):
    for r in checks:
        key = tuple(str(r[k]) for k in KEY)
        if expected.pop(key, None) != {k: str(v) for k, v in r.items()}:
            raise ArithmeticError("4.9 baseline mismatch")


def aggregate(rows, split, config, level, k, selector):
    """Column-aligned comparisons; errors on misses are never imputed."""
    label = dict(split=split, config=config, level=level, step=k, selector=selector)
    block = np.asarray(rows, dtype=float)
    if block.shape[1:] != (len(BANKS), len(FIELDS)):
        raise ArithmeticError("Unpaired banks")
    totals, contrasts = [], []
    for j, bank in enumerate(BANKS):
        values = block[:, j]
        sums = dict(zip(METRICS, values[:, :len(METRICS)].sum(0).astype(int), strict=True))
        mae = {name.replace("error", "mae"): float(np.nansum(values[:, idx])/sums["detected"])
               if sums["detected"] else None for idx, name in enumerate(ERRORS, len(METRICS))}
        totals.append(dict(**label, bank=bank, n=len(rows), **sums, **mae))
        if bank not in VARIANTS:
            continue
        for m, control in enumerate(CONTROLS):
            delta = values[:, :len(METRICS)]-block[:, m, :len(METRICS)]
            changes = {}
            for idx, name in enumerate(METRICS):
                changes[name+"_gain"] = int((delta[:, idx] == 1).sum())
                changes[name+"_loss"] = int((delta[:, idx] == -1).sum())
                changes[name] = int(delta[:, idx].sum())
            contrasts.append(dict(**label, bank=bank, control=control, n=len(rows), **changes))
    return totals, contrasts


def qualifies(row):
    if row["detected"] < 0:
        return False
    if row["step"] == 32:
        return all(row[k] > 0 for k in PRIMARY)
    extra = ("final_f1", "final_f2") if row["step"] == 0 else ()
    return all(row[k] >= 0 for k in (*PRIMARY, *extra))


def summarize(groups):
    totals, contrasts = [], []
    combined = defaultdict(list)
    for (split, config, level, k, selector), rows in groups.items():
        if len(rows) != (6 if k == 0 else 120):
            raise ArithmeticError("Unexpected per-configuration denominator")
        for part in (split, "all"):
            combined[part, "all", level, k, selector].extend(rows)
    combined.update(groups)
    for key, rows in combined.items():
        scores, pairs = aggregate(rows, *key)
        totals.extend(scores)
        contrasts.extend(pairs)
    decisions = defaultdict(list)
    for row in contrasts:
        if row["config"] == "all":
            decisions[row["split"], row["bank"], row["control"]].append(row)
    acceptance = []
    for (split, bank, control), rows in decisions.items():
        if len(rows) != 2*len(LEVELS):
            raise ArithmeticError("Missing acceptance conditions")
        failures = [f'{r["level"]}:{r["step"]}:{r["selector"]}' for r in rows if not qualifies(r)]
        acceptance.append(dict(split=split, bank=bank, control=control, passed=int(not failures),
                               failed=len(failures), conditions=" ".join(failures)))
    return dict(summary=totals, paired=contrasts, acceptance=acceptance)


def collect(rows, groups):
    seen = set()
    for start in range(0, len(rows), len(BANKS)):
        batch = rows[start:start+len(BANKS)]
        key = batch[0][:8]
        config, split, draw, seed, level, k, i, selector = key
        if (key in seen or tuple(r[8] for r in batch) != BANKS or any(r[:8] != key for r in batch)
                or (level, k) not in LEVELS or i not in range(8, 14) or selector not in SELECTORS
                or (k == 0 and (draw or seed)) or (k and seed != baseline.noise_seed(config, draw))):
            raise ArithmeticError("Unpaired or duplicate trial")
        seen.add(key)
        groups[split, config, level, k, selector].append([r[9:] for r in batch])
    if len(seen) != 12*(2+6*len(baseline.DRAWS)):
        raise ArithmeticError("Incomplete design")


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in baseline.previous.baseline.panel() if t[1].entry_db == 0]
    zoom.panel.check_panel(tasks)
    expected = reference()
    groups = defaultdict(list)
    output.mkdir(mode=0o700)
    with (output/"frames.csv").open("x", newline="") as frames, (
            output/"diagnostics.csv").open("x", newline="") as diagnostics:
        writer = csv.writer(frames, lineterminator="\n")
        diag = csv.writer(diagnostics, lineterminator="\n")
        writer.writerow(("config", "split", "draw", "seed", "level", "step", "frame",
                         "selector", "bank", *FIELDS))
        diag.writerow(("config", "split", "draw", "level", "step", "bank", "unresolved"))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rows, checks, status in pool.map(evaluate, tasks):
                validate(checks, expected)
                collect(rows, groups)
                writer.writerows(rows)
                diag.writerows(status)
                print(f"Completed {len(groups)//16}/{len(tasks)} configurations", flush=True)
    if expected or len(groups) != 24*16:
        raise ArithmeticError("Missing frozen controls or groups")
    tables = summarize(groups)
    verify()
    for name, records in tables.items():
        baseline.prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
