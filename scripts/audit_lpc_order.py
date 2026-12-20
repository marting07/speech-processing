"""Paired synthetic audit of frozen Burg/Temporal/Adaptive. CSV to stdout only."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_pitch import mix
from scripts.benchmark_robust_formants import fresh
from signal_lab.pole_models import ORDERS, prepare, fit_bank
from signal_lab.robust_formants import candidates, evaluate
from signal_lab.vocal_tract import FS, synthesize

POINTS = ((702, 1410, 2650), (318, 2160, 3110), (473, 918, 2460),
          (467, 1840, 2770), (357, 875, 2290), (598, 1610, 2890))
PITCHES = (101, 157, 231)
TOL = 100


def challenge():
    for moving in (False, True):
        for i, start in enumerate(POINTS):
            end = POINTS[(i+1) % len(POINTS)] if moving else start
            for k, f0 in enumerate(PITCHES):
                audio, ref = synthesize(start, end, widths=(74, 108, 152), seconds=.5, f0=f0)
                for level in (None, 30, 20, 10):
                    for repeat in range(1 if level is None else 4):
                        seed = 7100001 + 100000*int(moving) + 10000*i + 100*k + 7*repeat
                        x = mix(audio.samples, seed, level)
                        yield ("glide" if moving else "static", str(i), f0,
                               str(level or "clean"), x, ref)


def order_events(orders):
    """A missing order breaks the run and never counts as a switch."""
    valid = orders > 0
    previous = np.r_[0, orders[:-1]][:len(orders)]
    pair = valid & (previous > 0)
    change = pair & (orders != previous)
    age = np.zeros(len(orders), dtype=int)
    for i, p in enumerate(orders):
        if p:
            age[i] = age[i-1]+1 if i and orders[i-1] == p else 1
    ends = valid & (orders != np.r_[orders[1:], 0][:len(orders)])
    return pair, change, age, age[ends].tolist()


def pole_evidence(panel, bank, fit, target):
    """Post hoc only: was there an eligible pole near the true F3?"""
    near = np.zeros(len(target), bool)
    supported = np.zeros_like(near)
    for i, p in enumerate(fit.orders):
        if not p:
            continue
        z = bank.roots[p][i]
        stable = z[(z.imag > 1e-7) & (abs(z) < 1.)]
        near[i] = np.any(abs(FS*np.angle(stable)/(2*np.pi)-target[i]) <= TOL)
        if near[i]:
            supported[i] = any(abs(f-target[i]) <= TOL
                               for f, _ in candidates(z, panel.magnitude[i]))
    return near, supported


def outcomes(fit, truth, near, supported):
    """Counts on all frames. Five mutually exclusive F3 failure types."""
    error = fit.states[:, :3]-truth
    detected = np.isfinite(error).all(1)
    hit = abs(error[:, 2]) <= TOL
    raw = abs(fit.measured[:, 2]-truth[:, 2]) <= TOL
    joint = (abs(error) <= TOL).all(1)
    wrong = detected & ~hit & ~raw
    return dict(detected=detected, joint=joint, f3=hit, raw=raw,
                near=near, supported=supported,
                missing=~detected, no_pole=wrong & ~near,
                rejected=wrong & near & ~supported, not_chosen=wrong & supported,
                spoiled=raw & ~hit, rescued=~raw & hit,
                only_f3=~hit & (abs(error[:, :2]) <= TOL).all(1),
                low=error[:, 2] < -TOL, high=error[:, 2] > TOL)


def paired_frames(panel, truth):
    bank = fit_bank(panel, "Burg")
    fixed, mdl = (evaluate(panel, bank, rule, temporal=True, adaptive=True)
                  for rule in (8, "MDL"))
    pair, change, age, runs = order_events(mdl.orders)
    data = {"frames": np.ones(len(truth), bool), "pairs": pair, "switch": change}
    for p in ORDERS:
        data[f"p{p}"] = mdl.orders == p
    common = np.isfinite(fixed.states[:, 2]) & np.isfinite(mdl.states[:, 2])
    data["common"] = common
    for name, fit in (("fixed", fixed), ("mdl", mdl)):
        near, supported = pole_evidence(panel, bank, fit, truth[:, 2])
        for field, mask in outcomes(fit, truth, near, supported).items():
            data[f"{name}_{field}"] = mask
        error = abs(fit.states[:, 2]-truth[:, 2])
        data[f"{name}_common_abs"] = np.where(common, error, 0.)
        data[f"{name}_common_hit"] = common & (error <= TOL)
    for metric in ("joint", "f3"):
        a, b = data["fixed_"+metric], data["mdl_"+metric]
        data[metric+"_fixed_only"] = a & ~b
        data[metric+"_mdl_only"] = ~a & b
    data["fixed_pole_only"] = data["fixed_near"] & ~data["mdl_near"]
    data["mdl_pole_only"] = ~data["fixed_near"] & data["mdl_near"]
    return data, mdl.orders, age, runs


def masks(data, orders, age, point, f0):
    yield "all", data["frames"]
    yield "switch", data["switch"]
    yield "hold", data["pairs"] & ~data["switch"]
    yield "start", ~data["pairs"] & (orders > 0)
    yield "unvoiced", orders == 0
    yield "fixed_f3_only", data["f3_fixed_only"]
    yield "mdl_f3_only", data["f3_mdl_only"]
    yield "target_"+point, data["frames"]
    yield f"f0_{f0}", data["frames"]
    for p in ORDERS:
        current = data[f"p{p}"]
        yield f"order_{p}", current
        yield f"switch_to_{p}", current & data["switch"]
        yield f"hold_{p}", current & data["pairs"] & ~data["switch"]
        yield f"age5plus_{p}", current & (age >= 5)
        yield f"fixed_f3_only_{p}", current & data["f3_fixed_only"]
        yield f"mdl_f3_only_{p}", current & data["f3_mdl_only"]


def repeat_agreement(paths):
    same = total = 0
    for x, y in combinations(paths, 2):
        usable = (x > 0) & (y > 0)
        same += int(((x == y) & usable).sum())
        total += int(usable.sum())
    return same, total


def summarize(dataset):
    totals = defaultdict(Counter)
    runs = defaultdict(list)
    paths = defaultdict(list)
    fields = ()
    for group, point, f0, snr, samples, ref in dataset:
        if ref is None:
            continue
        panel = prepare(samples, FS)
        key = group, snr
        data, orders, age, lengths = paired_frames(panel, ref.frequencies(panel.times))
        if not fields:
            fields = tuple(data)
        paths[key, point, f0].append(orders)
        runs[key].extend(lengths)
        for label, mask in masks(data, orders, age, point, f0):
            row = totals[key, label]
            for field, values in data.items():
                row[field] += values[mask].sum().item()
            if mask.any():
                for metric in ("joint", "f3"):
                    margin = (int(data["fixed_"+metric][mask].sum())
                              - int(data["mdl_"+metric][mask].sum()))
                    winner = "fixed" if margin > 0 else "mdl" if margin < 0 else "tie"
                    row[f"{metric}_{winner}_clips"] += 1

    for (key, point, f0), seq in paths.items():
        same, total = repeat_agreement(seq)
        totals[key, "all"]["agree"] += same
        totals[key, "all"]["repeat_pairs"] += total
    for (key, label), row in totals.items():
        result = dict(group=key[0], snr=key[1], subset=label)
        result.update({k: row[k] for k in fields})
        for name in ("fixed", "mdl"):
            value = result.pop(name+"_common_abs")
            result[name+"_common_mae"] = round(value/row["common"], 3) if row["common"] else ""
        for metric in ("joint", "f3"):
            for outcome in ("fixed", "mdl", "tie"):
                key_name = f"{metric}_{outcome}_clips"
                result[key_name] = row[key_name]
        lengths = runs[key] if label == "all" else []
        result.update(runs=len(lengths) if label == "all" else "",
                      singleton=lengths.count(1) if label == "all" else "",
                      median_run=float(np.median(lengths)) if lengths else "",
                      agree=row["agree"] if label == "all" else "",
                      repeat_pairs=row["repeat_pairs"] if label == "all" else "")
        yield result


def check_previous(rows):
    """Compare the two matched arms with the existing 4.1 reference, read-only."""
    with (ROOT/"docs/formants41_fresh.csv").open() as stream:
        expected = {(r["group"], r["snr"], r["order"]): r for r in csv.DictReader(stream)
                    if r["model"] == "Burg" and r["order"] in ("8", "MDL")
                    and r["selection"] == "temporal" and r["kalman"] == "adaptive"
                    and r["group"] != "control"}
    for r in rows:
        if r["subset"] != "all":
            continue
        for name, order in (("fixed", "8"), ("mdl", "MDL")):
            old = expected.pop((r["group"], r["snr"], order))
            if (r["frames"], r[name+"_detected"], r[name+"_joint"]) != tuple(
                    int(old[k]) for k in ("frames", "detected", "correct")):
                raise ValueError("Stage 4.1 counts changed")
            if name == "mdl" and any(r[f"p{p}"] != int(old[f"p{p}"]) for p in ORDERS):
                raise ValueError("MDL order counts changed")
    if expected:
        raise ValueError("Incomplete stage 4.1 replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("replay", "challenge"))
    args = parser.parse_args()
    rows = list(summarize(fresh() if args.panel == "replay" else challenge()))
    if args.panel == "replay":
        check_previous(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
