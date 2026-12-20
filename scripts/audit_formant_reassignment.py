"""4.7.5: trace the registered 4.7.4 losses and recovery on synthetic /u/."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_formant_highband as prior
from signal_lab.formant_assignment import replay as replay_path
from signal_lab.formant_reassignment import compare

MANIFEST = "d5d49126fb4bbdca2b11d067e6ac59e6304791bbb7227df38a4b581c7dc2db6d"
ENDPOINTS = ((20, 20), (20, 10))
EVENTS = ("loss", "gain", "kept", "miss")


def verify():
    prior.verify()
    manifest = ROOT/"docs/formant_highband_474.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.7.4 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen input: {name}")


def verify_prior(groups, differences, controls):
    prior.check_controls(controls)
    for table, rows in prior.tables(groups, differences).items():
        with (ROOT/f"docs/formant_highband_{table}_474.csv").open(newline="") as stream:
            for expected, actual in zip(csv.DictReader(stream), rows, strict=True):
                if expected != {k: str(v) for k, v in actual.items()}:
                    raise ArithmeticError(f"4.7.4 parity failure: {table}")


def reconstruct(audio):
    fit, frames = prior.replay(audio)
    bank = prior.extract(audio, frames)
    replay, pools, path = replay_path(audio)
    for attr in ("times", "measured", "smoothed", "local", "orders", "bandwidth"):
        if not np.array_equal(getattr(fit, attr), getattr(replay, attr), equal_nan=True):
            raise ArithmeticError("Different frozen paths")
    return fit, frames, bank, pools, path


def trace(config, condition, versions, steady):
    before, after = [reconstruct(wave) for key, wave in prior.mixtures(*versions)
                     if key in ENDPOINTS]
    times = before[0].times
    if not np.array_equal(times, after[0].times):
        raise ArithmeticError("Unpaired frames")
    ref = condition.reference(times)
    indices = np.flatnonzero(prior.masks(times)["steady"])
    for i, cells in zip(indices, steady, strict=True):
        row, margin = compare(before, after, i, ref[i])
        for prefix, key in zip(("before", "after"), ENDPOINTS, strict=True):
            for role, stem in (("F2", ""), ("F3", "f3_")):
                for field, name in (("candidate", "lpc12"), ("hit", "final")):
                    if row[f"{prefix}_{stem}{name}"] != cells[key][role][field]:
                        raise ArithmeticError("Frame disagreement with 4.7.4")
        delta = cells[ENDPOINTS[1]]["F2"]["pre_f2"]-cells[ENDPOINTS[0]]["F2"]["pre_f2"]
        label = dict(config=config, frame=int(i), local_control=int(abs(delta) <= .1))
        detail = dict(**label, delta_snr=round(float(delta), 8), ref2=round(ref[i, 1], 6),
                      ref3=round(ref[i, 2], 6), **row)
        if margin is not None:
            margin = dict(**label, event=row["event"], failure=row["failure"], **margin)
        yield detail, margin


def summary(rows, margins):
    if len(rows) != 672 or len({(r["config"], r["frame"]) for r in rows}) != 672:
        raise ArithmeticError("Missing or duplicate stable frames")
    counts, costs, reasons = [], [], []
    for scope in ("all", "local"):
        selected = [r for r in rows if scope == "all" or r["local_control"]]
        expected = (672, 241, 1) if scope == "all" else (642, 231, 1)
        events = Counter(r["event"] for r in selected)
        if (len(selected), events["loss"], events["gain"]) != expected:
            raise ArithmeticError("Unexpected endpoint counts")
        for event in EVENTS:
            group = [r for r in selected if r["event"] == event]
            stats = dict(scope=scope, event=event, frames=len(group),
                         configurations=len({r["config"] for r in group}))
            for key in ("both_detected", "f3_jump", "f3_order_change"):
                stats[key] = sum(r[key] for r in group)
            for key in ("f2_candidate", "f3_candidate", "f3_union", "f3_result"):
                for name in EVENTS:
                    stats[f"{key}_{name}"] = sum(r[key] == name for r in group)
            for prefix in ("before", "after"):
                for field in ("lpc12", "admitted", "feasible", "local", "dp", "final",
                              "f3_lpc12", "f3_admitted", "f3_feasible", "joint", "f3_dp",
                              "f3_final", "f2_at_f3", "f3_at_f2"):
                    key = f"{prefix}_{field}"
                    stats[key] = sum(r[key] for r in group)
            counts.append(stats)
            if event not in ("loss", "gain"):
                continue
            affected = [m for m in margins if m["event"] == event
                        and (scope == "all" or m["local_control"])]
            for failure in sorted({r["failure"] for r in group}):
                subset = [r for r in group if r["failure"] == failure]
                failed = "after" if event == "loss" else "before"
                reasons.append(dict(scope=scope, event=event, failure=failure, frames=len(subset),
                                    **{k: sum(r[failed+"_"+k] for r in subset)
                                       for k in ("lpc12", "admitted", "feasible", "joint",
                                                 "local", "dp", "f2_at_f3", "f3_at_f2")}))
            if len(affected) != sum(r["failure"] in ("dp_loss", "local_and_dp") for r in group):
                raise ArithmeticError("Incorrect number of cost diagnostics")
            if affected:
                fields = ("point", "local", "edge_f1", "edge_f2", "edge_f3", "gap")
                costs.append(dict(scope=scope, event=event, frames=len(affected),
                                  **{k: sum(m["reason"] == k for m in affected)
                                     for k in ("local", "continuity", "neither_improves", "tie")},
                                  **{k: sum(m["lock"] == k for m in affected)
                                     for k in ("blocked", "extra", "equal")},
                                  **{"mean_"+k: round(float(np.mean([m[k] for m in affected])), 7)
                                     for k in fields}))
    return dict(events=counts, reasons=reasons, costs=costs, frames=rows, margins=margins)


def run(output):
    if output.exists():
        raise FileExistsError("Choose a fresh directory")
    verify()
    controls = {name: defaultdict(list) for name in ("bands", "groups", "changes")}
    groups, differences = defaultdict(list), defaultdict(list)
    rows, margins = [], []
    for config, (condition, versions) in enumerate(prior.panel(), 1):
        steady = []
        for region, values in prior.evaluate(condition, versions, controls):
            prior.aggregate(groups, differences, region, values, config)
            if region == "steady":
                steady.append(values)
        for row, margin in trace(config, condition, versions, steady):
            rows.append(row)
            if margin is not None:
                margins.append(margin)
        if config % 12 == 0:
            print(f"Processed {config} configurations", flush=True)
    verify_prior(groups, differences, controls)
    results = summary(rows, margins)
    verify()
    output.mkdir(mode=0o700)
    for name, records in results.items():
        if records:
            prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
