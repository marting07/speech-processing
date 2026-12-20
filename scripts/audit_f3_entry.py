"""4.8.13: controlled -12 versus 0 dB entry on the same noise draws."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_noise as baseline
from scripts import audit_f3_pairs as previous
from signal_lab import f3_supply
from signal_lab.burg_geometry import extract
from signal_lab.f3_entry import (LEVELS, MOVEMENT, SNR_FIELDS, attenuate, decisions, geometry,
                                 global_snr, local_snr, paired_mix, paired_motion)
from signal_lab.f3_noise import DRAWS, measure, noise_seed
from signal_lab.formant_energy import spectra
from signal_lab.pole_models import ORDERS

prior = previous.prior
MANIFEST = "3c8485efcc4d77f97447f299429b040149ec13de4ef4b4defba93f723b77bdc2"


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_pairs_4812.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.12 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def analyze_level(condition, dry, clean_bank, clean_spec, wave, noise, noise_spec):
    data = baseline.previous.infer(dry, wave)
    supply = f3_supply.analyze(wave)
    bank = extract(wave)
    times = data[0]
    if not all(np.array_equal(times, other) for other in (supply[0].times, bank.times, clean_bank.times)):
        raise ArithmeticError("Frame grids differ")
    if not np.allclose(clean_spec[1]+noise_spec[1], bank.spectrum, atol=1e-10, rtol=0):
        raise ArithmeticError("Spectral reconstruction mismatch")
    ref = condition.reference(times)
    snr = global_snr(dry, noise)
    results = {}
    for i in np.flatnonzero(prior.masks(times)["transition"]).tolist():
        records = {path: measure(data, ref[i], i, path, None) for path in baseline.PATHS}
        detail = f3_supply.measure(supply, i, ref[i], records["4.5"], records["D"])
        values = dict(global_db=snr, **local_snr(clean_spec[:, i], noise_spec[:, i], ref[i, 2]),
                      **decisions(records), stage=detail["stage_union"],
                      absent=int(detail["group"] == "missing" and detail["stage_union"] == "absent"),
                      wide=int(detail["group"] == "missing" and detail["stage_union"] == "wide"))
        motion = {p: geometry(clean_bank, bank, i, p, ref[i, 2]) for p in ORDERS}
        results[i] = values, motion, detail, records
    return results


def evaluate(task):
    config, condition, zero, _ = task
    if condition.entry_db != 0 or condition.vowel != "i":
        raise ValueError("Expected /i/ reference at 0 dB")
    sources = {"weak": attenuate(zero), "zero": zero}
    banks = {name: extract(x) for name, x in sources.items()}
    clean = {name: spectra(x) for name, x in sources.items()}
    frames, poles, controls = [], [], []
    for draw in DRAWS:
        seed = noise_seed(config, draw)
        waves, noise = paired_mix(zero, seed)
        spectrum = spectra(noise)
        results = {name: analyze_level(condition, sources[name], banks[name], clean[name],
                                       waves[name], noise, spectrum) for name in LEVELS}
        for i in range(8, 14):
            label = dict(config=config, draw=draw, seed=seed, frame=i)
            a, b = results["weak"][i], results["zero"][i]
            if a[2]["f3_ref"] != b[2]["f3_ref"]:
                raise ArithmeticError("Reference drift")
            frame = dict(**label, f3_ref=b[2]["f3_ref"])
            for name in LEVELS:
                frame.update({name+"_"+k: v for k, v in results[name][i][0].items()})
            frames.append(frame)
            for p in ORDERS:
                poles.append(dict(**label, order=p, **paired_motion(a[1][p], b[1][p])))
            controls.append((label, b[1], b[2], b[3]))
    return frames, poles, controls


def check_reference(controls):
    configs = {label["config"] for label, *_ in controls}
    if configs != set(range(97, 145, 2)) or len(controls) != 2880:
        raise ArithmeticError("Unexpected reference cohort")

    def index(name, *extra):
        rows = baseline.read(name)
        return {(int(r["config"]), int(r["draw"]), int(r["frame"]), *(r[k] for k in extra)): r
                for r in rows if int(r["config"]) in configs}

    old = index("formant_noise_observations_4810.csv", "path")
    supply = index("formant_supply_observations_4811.csv")
    pairs = index("formant_pairs_pairs_4812.csv", "order")

    def check(frozen, row):
        for k, value in row.items():
            if frozen[k] != str(value):
                raise ArithmeticError(f"Frozen reference mismatch: {k}")

    for label, motion, detail, records in controls:
        key = tuple(label[k] for k in ("config", "draw", "frame"))
        check(supply.pop(key), dict(**label, **detail))
        for path, obs in records.items():
            fields = ("detected", "available", "viable", "selected_hz", *baseline.OUTCOMES)
            check(old.pop((*key, path)), dict(**label, **{k: obs[k] for k in fields}))
        if detail["group"] == "available" or (detail["group"] == "missing"
                                              and detail["stage_union"] == "absent"):
            for p, row in motion.items():
                check(pairs.pop((*key, str(p))), row)
    if old or supply or pairs:
        raise ArithmeticError("Unmatched historical rows")


def partitions(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups["all", "all"].append(r)
        for k in keys:
            groups[k, r[k]].append(r)
    return groups.items()


def binary(items, key):
    pairs = [(r["weak_"+key], r["zero_"+key]) for r in items]
    gain = pairs.count((0, 1))
    loss = pairs.count((1, 0))
    return dict(weak=sum(x for x, _ in pairs), zero=sum(y for _, y in pairs),
                gain=gain, loss=loss, net=gain-loss)


def differences(items, key):
    pairs = [(r["weak_"+key], r["zero_"+key]) for r in items]
    if not pairs:
        return dict(weak="", zero="", delta="")
    return dict(weak=median(x for x, _ in pairs), zero=median(y for _, y in pairs),
                delta=median(y-x for x, y in pairs))


def summarize(frames, poles):
    outcomes, snr, movement = [], [], []
    keys = [k[5:] for k in frames[0] if k.startswith("weak_")
            and k[5:] not in (*SNR_FIELDS, "stage")]
    for (factor, value), items in partitions(frames, ("frame", "config", "draw")):
        label = dict(factor=factor, value=value, n=len(items))
        for k in keys:
            outcomes.append(dict(**label, metric=k, **binary(items, k)))
        for k in SNR_FIELDS:
            snr.append(dict(**label, metric=k, **differences(items, k)))
    grouped = defaultdict(list)
    for row in poles:
        grouped[row["order"]].append(row)
    for order, rows in grouped.items():
        for (_, frame), items in partitions(rows, ("frame",)):
            for rule in ("both", "agree_both"):
                subset = [r for r in items if r[rule]]
                for k in (*MOVEMENT, "abs_r"):
                    movement.append(dict(order=order, frame=frame, rule=rule, metric=k,
                                         n=len(items), matched=len(subset),
                                         weak_matches=sum(r["weak_match"] == "paired" for r in items),
                                         zero_matches=sum(r["zero_match"] == "paired" for r in items),
                                         **differences(subset, k)))
    return dict(frames=frames, poles=poles, outcomes=outcomes, snr=snr, movement=movement)


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [task for task in baseline.panel() if task[1].entry_db == 0]
    frames, poles, controls = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for a, b, c in pool.map(evaluate, tasks):
            frames.extend(a)
            poles.extend(b)
            controls.extend(c)
    check_reference(controls)
    if len({r["seed"] for r in frames}) != 480 or len(poles) != 11520:
        raise ArithmeticError("Incomplete paired design")
    tables = summarize(frames, poles)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in tables.items():
        prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
