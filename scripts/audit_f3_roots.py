"""4.9.6: paired weak-entry LPC roots and archived coherent-error controls."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_paths as paths
from signal_lab import robust_lpc as lpc
from signal_lab.f3_entry import attenuate, paired_mix
from signal_lab.f3_paths import coherent, supply
from signal_lab.f3_regressions import describe, reconstruct
from signal_lab.f3_reliability import indicators
from signal_lab.f3_roots import EVENTS, STATES, compare, union
from signal_lab.formant_motion import describe as poles

prior = paths.prior
MANIFEST = "b18734c6385805c528ef19c1e949b24fc2521b943cc475a4494dfe2cfd1c6cde"
ORDERS = (*lpc.ORDERS, "union")
ROUTES = {"4.5": "base", "D": "variant_d"}


def verify():
    paths.verify()
    manifest = ROOT/"docs/formant_paths_495.sha256"
    digest = prior.context.width.prior.digest
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.9.5 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def analyze(audio, tracking):
    """Extract the two banks independently of any clean/noisy pairing or labels."""
    panel = lpc.prepare(audio, lpc.FS)
    grid = np.flatnonzero(prior.context.width.prior.masks(panel.times)["transition"]).tolist()
    if grid != list(range(8, 14)):
        raise ArithmeticError("Transition grid changed")
    models, _ = lpc.estimators(panel)
    active = {i: j for j, i in enumerate(np.flatnonzero(panel.periodic))}
    banks = {}
    for bank in prior.previous.VARIANTS:
        coeff = models[bank]
        roots = {p: lpc.durand_kerner(coeff[p]) for p in lpc.ORDERS}
        raw, groups = {}, {}
        for i in grid:
            if i not in active:
                groups[i] = dict.fromkeys(lpc.ORDERS)
                continue
            raw[i] = {p: z[active[i]] for p, z in roots.items()}
            groups[i] = {p: poles(z, panel.magnitude[i]) for p, z in raw[i].items()}
        result = lpc.track_bank(panel, coeff) if tracking else None
        banks[bank] = groups, raw, result
    return panel, banks


def controls(result, raw, targets, label):
    for selector, field in ROUTES.items():
        trace = result.paths[selector]
        history = reconstruct(trace, result.pools)
        prior.context.width.protect(trace, history)
        for i, target in targets.items():
            frame = result.pools[i]
            obs = describe(trace, result.pools, history, i, target)
            check = dict(**label, selector=selector, frame=i, target_hz=target,
                         **{"new_"+k: v for k, v in obs.items()})
            details = None
            if frame is not None:
                risk = indicators(trace, history, frame, i)
                if coherent(risk):
                    counts, _ = supply(raw[i], frame, target)
                    details = dict(**risk, **counts, local=obs["local_hz"],
                                   own_final=obs["final_hz"], target_hz=target)
            yield check, details


def evaluate(task):
    config, condition, source, _ = task
    clean = attenuate(source)
    dry_panel, dry = analyze(clean, False)
    frames, checks = [], []
    for draw in prior.benchmark.DRAWS:
        seed = prior.benchmark.noise_seed(config, draw)
        waves, noise = paired_mix(source, seed)
        if not np.array_equal(clean+noise, waves["weak"]):
            raise ArithmeticError("Not the same additive mixture")
        panel, wet = analyze(waves["weak"], True)
        if not np.array_equal(dry_panel.times, panel.times):
            raise ArithmeticError("Misaligned clean/noisy frames")
        ref = condition.reference(panel.times)
        targets = {i: float(ref[i, 2]) for i in range(8, 14)}
        for bank, (groups, raw, result) in wet.items():
            label = dict(config=config, draw=draw, seed=seed, bank=bank, split=prior.split(condition))
            checks.extend(controls(result, raw, targets, label))
            for i, target in targets.items():
                left, right = dry[bank][0][i], groups[i]
                a, b = bool(dry_panel.periodic[i]), bool(panel.periodic[i])
                for order in ORDERS:
                    if order == "union":
                        values = dict(clean=union(left, target, a), noisy=union(right, target, b))
                    else:
                        values = compare(left[order], right[order], target, a, b)
                    frames.append(dict(**label, frame=i, target_hz=target, order=order,
                                       base=None, variant_d=None, **values))
    return frames, checks


def validate(frames, checks):
    read = prior.previous.read
    expected = {prior.key(r): r for r in read("formant_regressions_frames_491.csv")}
    archive = {prior.key(r): r for r in read("formant_paths_frames_495.csv")}
    if len(expected) != 11520 or len(archive) != 5028:
        raise ArithmeticError("Different original panel")
    cases = {}
    for row, details in checks:
        k = prior.key(row)
        original = expected.pop(k)
        if any(str(v) != original[name] for name, v in row.items() if name != "split"):
            raise ArithmeticError(f"4.9.1 decision changed: {k}")
        old = archive.pop(k, None)
        if (old is None) != (details is None):
            raise ArithmeticError("Different coherent subset")
        if old is not None:
            if any(("" if v is None else str(v)) != old[name] for name, v in details.items()):
                raise ArithmeticError(f"4.9.5 geometry changed: {k}")
            cases[k] = old["cause"]
    if expected or archive:
        raise ArithmeticError("Missing frozen observations")
    keys = set()
    for r in frames:
        key = (r["config"], r["draw"], r["bank"], r["frame"], r["order"])
        if key in keys:
            raise ArithmeticError("Duplicate pair")
        keys.add(key)
        for selector, field in ROUTES.items():
            r[field] = cases.get(prior.key(dict(r, selector=selector)))
    if len(keys) != 28800:
        raise ArithmeticError("Incomplete paired design")


def summary(items):
    clean = Counter(r["clean"] for r in items)
    noisy = Counter(r["noisy"] for r in items)
    kept = sum(r["clean"] == r["noisy"] == "accepted" for r in items)
    return dict(n=len(items), kept=kept, lost=clean["accepted"]-kept,
                gained=noisy["accepted"]-kept,
                **{"clean_"+k: clean[k] for k in STATES},
                **{"noisy_"+k: noisy[k] for k in STATES})


def movement(items):
    events = Counter(r["event"] for r in items)
    pairs = [r for r in items if r["delta_hz"] is not None]
    if sum(events[k] for k in EVENTS) != len(items):
        raise ArithmeticError("Unknown event")
    return dict(n=len(items), **{k: events[k] for k in EVENTS},
                paired=len(pairs), replacement=sum(r["replacement"] for r in pairs),
                shift_and_wide=sum(r["event"] == "shift" and r["dst_bw"] > 600 for r in pairs),
                up=sum(r["delta_hz"] > 0 for r in pairs),
                down=sum(r["delta_hz"] < 0 for r in pairs),
                median_abs_hz=median(abs(r["delta_hz"]) for r in pairs) if pairs else None,
                median_bw_change=median(r["delta_bw"] for r in pairs) if pairs else None,
                median_radius_change=median(r["delta_radius"] for r in pairs) if pairs else None)


def summarize(frames):
    groups = defaultdict(list)
    for r in frames:
        prefix = r["split"], r["bank"], r["order"]
        groups[(*prefix, "both", "panel")].append(r)
        for selector, field in ROUTES.items():
            if r[field] is not None:
                groups[(*prefix, selector, r[field])].append(r)
                if r[field] != "hit":
                    groups[(*prefix, selector, "errors")].append(r)
    totals, motion, transitions = [], [], []
    for (split, bank, order, selector, cohort), items in groups.items():
        label = dict(split=split, bank=bank, order=order, selector=selector, cohort=cohort)
        totals.append(dict(**label, **summary(items)))
        if order != "union":
            motion.append(dict(**label, **movement(items)))
        cells = Counter((r["clean"], r["noisy"]) for r in items)
        for (clean, noisy), count in sorted(cells.items()):
            transitions.append(dict(**label, clean=clean, noisy=noisy, n=count))
    return dict(frames=frames, summary=totals, motion=motion, transitions=transitions)


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in prior.benchmark.previous.baseline.panel() if t[1].entry_db == 0]
    prior.check_panel(tasks)
    frames, checks = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rows, decisions in pool.map(evaluate, tasks):
            frames.extend(rows)
            checks.extend(decisions)
    validate(frames, checks)
    tables = summarize(frames)
    verify()
    output.mkdir(mode=0o700)
    for name, records in tables.items():
        prior.context.width.prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
