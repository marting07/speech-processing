"""4.9.7: offline fixed-noise ramp for the two frozen LPC banks."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_roots as prior
from signal_lab.f3_ramp import CROSSES, STEPS, inspect

MANIFEST = "e328679103763a8ed7bf181a60a0554a7a3ce9183c2b501e95b8cd4cdcf0cc54"
INDICES = range(STEPS+1)
KEY = ("config", "draw", "seed", "bank", "frame", "order")


def verify():
    prior.verify()
    manifest = ROOT/"docs/formant_roots_496.sha256"
    digest = prior.prior.context.width.prior.digest
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.9.6 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def ramp(clean, noise, wet, dry):
    if not np.array_equal(clean+noise, wet):
        raise ArithmeticError("Different noise or dry source")
    levels = [dry]
    for k in range(1, STEPS+1):
        wave = clean+(k/STEPS)*noise
        wave.flags.writeable = False
        panel, banks = prior.analyze(wave, False)
        if not np.array_equal(panel.times, dry[0].times):
            raise ArithmeticError("Different frame grid")
        levels.append((panel, banks))
    return levels


def evaluate(task):
    config, condition, source, _ = task
    clean = prior.attenuate(source)
    dry = prior.analyze(clean, False)
    rows, ends, unions = [], [], []
    for draw in prior.prior.benchmark.DRAWS:
        seed = prior.prior.benchmark.noise_seed(config, draw)
        waves, noise = prior.paired_mix(source, seed)
        levels = ramp(clean, noise, waves["weak"], dry)
        ref = condition.reference(dry[0].times)
        for bank in prior.prior.previous.VARIANTS:
            for i in range(8, 14):
                target = float(ref[i, 2])
                label = dict(config=config, draw=draw, seed=seed, bank=bank,
                             split=prior.prior.split(condition), frame=i, target_hz=target)
                active = [bool(p.periodic[i]) for p, _ in levels]
                series = [banks[bank][0][i] for _, banks in levels]
                states = [prior.union(g, target, flag) for g, flag in zip(series, active, strict=True)]
                unions.append(dict(**label, order="union",
                                   **{f"state{k}": s for k, s in enumerate(states)}))
                ends.append(dict(**label, order="union", clean=states[0], noisy=states[-1]))
                block = []
                for order in prior.lpc.ORDERS:
                    groups = [g[order] for g in series]
                    direct = prior.compare(groups[0], groups[-1], target, active[0], active[-1])
                    ends.append(dict(**label, order=order, **direct))
                    result = inspect(groups, active, target)
                    paired = result["fine_direct"] in ("same", "different", "second_only")
                    if paired != (direct["dst_hz"] is not None):
                        raise ArithmeticError("Direct association mismatch")
                    if result["fine_direct"] == "same" and result[f"hz{STEPS}"] != direct["dst_hz"]:
                        raise ArithmeticError("Different direct frequency")
                    block.append(dict(**label, order=order, **result))
                common = int(all(r["fine_first"] is not None for r in block))
                for k, state in enumerate(states):
                    if (state == "accepted") != any(r[f"state{k}"] == "accepted" for r in block):
                        raise ArithmeticError("Inconsistent union")
                rows.extend(dict(**r, common=common) for r in block)
    return rows, ends, unions


def key(r):
    return tuple(str(r[k]) for k in KEY)


def validate(rows, ends, unions):
    archive = prior.prior.previous.read("formant_roots_frames_496.csv")
    expected = {key(r): r for r in archive}
    if len(archive) != 28800 or len(expected) != len(archive):
        raise ArithmeticError("Invalid frozen panel")
    for end in ends:
        old = expected[key(end)]
        if any(("" if v is None else str(v)) != old[k] for k, v in end.items()):
            raise ArithmeticError("4.9.6 endpoint mismatch")
    if len({key(r) for r in ends}) != len(ends) or len(ends) != len(expected):
        raise ArithmeticError("Missing or duplicate endpoint")
    for r in (*rows, *unions):
        old = expected.pop(key(r))
        for field in prior.ROUTES.values():
            r[field] = old[field]
        if r["state0"] != old["clean"] or r[f"state{STEPS}"] != old["noisy"]:
            raise ArithmeticError("Different endpoint coverage")
    if expected:
        raise ArithmeticError("Missing trajectories")


def progress(items, k):
    live = [r for r in items if r[f"hz{k}"] is not None]
    return dict(linked=len(live), valid=sum(r[f"valid{k}"] for r in live),
                continuous=sum(r["fine_lost"] is None or r["fine_lost"] > k for r in live),
                moved=sum(r["fine_movement"] == k for r in items),
                first_frequency=sum(r["fine_frequency"] == k for r in items),
                first_width=sum(r["fine_width"] == k for r in items),
                broken=sum(r["fine_break"] == k for r in items),
                replaced=sum(r["fine_replacement"] == k for r in items),
                median_abs_hz=median(abs(r[f"hz{k}"]-r["hz0"]) for r in live) if live else None,
                median_delta_bw=median(r[f"bw{k}"]-r["bw0"] for r in live) if live else None)


def totals(items, mode):
    events = Counter(r[mode+"_first"] for r in items)
    anchors = len(items)-events[None]
    if sum(events[c] for c in CROSSES) != anchors:
        raise ArithmeticError("Unbalanced crossing categories")
    return dict(n=len(items), anchors=anchors, **{c: events[c] for c in CROSSES},
                complete=sum(r[mode+"_stop"] == "complete" for r in items),
                ambiguous=sum(r[mode+"_stop"] == "ambiguous" for r in items),
                retained=sum(r[mode+"_retained"] == 1 for r in items),
                uninterrupted=sum(r[mode+"_uninterrupted"] == 1 for r in items),
                reentry=sum(r[mode+"_reentry"] is not None for r in items),
                replacement=sum(r[mode+"_replacement"] is not None for r in items))


def sensitivity(items):
    result = dict(n=len(items))
    for field in ("fine_direct", "coarse_direct", "fine_coarse"):
        counts = Counter(r[field] for r in items)
        for outcome in ("same", "different", "first_only", "second_only", "neither", "no_anchor"):
            result[field+"_"+outcome] = counts[outcome]
    both = [r for r in items if r["fine_coarse"] in ("same", "different")]
    result["cross_changed"] = sum(r["fine_first"] != r["coarse_first"] for r in both)
    result["cross_changed_same_end"] = sum(r["fine_first"] != r["coarse_first"]
                                           and r["fine_coarse"] == "same" for r in both)
    return result


def summarize(rows, unions):
    groups = defaultdict(list)
    for r in (*rows, *unions):
        prefix = r["split"], r["bank"], r["order"]
        groups[(*prefix, "both", "panel")].append(r)
        if r.get("common"):
            groups[(*prefix, "both", "common")].append(r)
        for selector, field in prior.ROUTES.items():
            if r[field]:
                cohort = "hit" if r[field] == "hit" else "errors"
                groups[(*prefix, selector, cohort)].append(r)
    curves, summary, agreement = [], [], []
    for (split, bank, order, selector, cohort), items in groups.items():
        label = dict(split=split, bank=bank, order=order, selector=selector, cohort=cohort)
        for k in INDICES:
            detail = progress(items, k) if order != "union" else {}
            curves.append(dict(**label, step=k, amplitude=k/STEPS, n=len(items),
                               accepted=sum(r[f"state{k}"] == "accepted" for r in items), **detail))
        if order != "union":
            for mode in ("fine", "coarse"):
                summary.append(dict(**label, mode=mode, **totals(items, mode)))
            agreement.append(dict(**label, **sensitivity(items)))
    return dict(paths=rows, curves=curves, summary=summary, agreement=agreement)


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in prior.prior.benchmark.previous.baseline.panel() if t[1].entry_db == 0]
    prior.prior.check_panel(tasks)
    rows, ends, unions = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for block, endpoints, coverage in pool.map(evaluate, tasks):
            rows.extend(block)
            ends.extend(endpoints)
            unions.extend(coverage)
    validate(rows, ends, unions)
    tables = summarize(rows, unions)
    verify()
    output.mkdir(mode=0o700)
    for name, records in tables.items():
        prior.prior.context.width.prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
