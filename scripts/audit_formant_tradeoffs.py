"""4.8.1: paired continuous and threshold outcomes on the synthetic panel."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_consensus_variants as prior
from signal_lab.formant_tradeoffs import ROLES, diagnose, error_counts, reconstruct

MANIFEST = "3a898101e023e752d5a9fdbca04c97bbf4f8294b1c085ce80575b250c85eca79"
STATES = ("gain", "loss", "kept", "miss")


def verify():
    prior.verify()
    manifest = ROOT/"docs/formant_consensus_48.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def validate_previous(groups, roles, wins):
    joint, individual = prior.tables(groups, roles)
    for table, rows in (("joint", joint), ("roles", individual),
                        ("decision", prior.decisions(groups, wins))):
        with (ROOT/f"docs/formant_consensus_{table}_48.csv").open(newline="") as stream:
            for expected, actual in zip(csv.DictReader(stream), rows, strict=True):
                if expected != {k: str(v) for k, v in actual.items()}:
                    raise ArithmeticError(f"4.8 parity failure: {table}")


def collect(cuts, details, config, vowel, snr, regions, ref, base, variant, pools):
    for region in ("transition", "steady"):
        for i in np.flatnonzero(regions[region]):
            if pools[i] is None:
                row = dict(event="omitted")
            else:
                row = diagnose(base, variant, pools[i], i, ref[i])
            record = dict(config=config, frame=int(i), snr=snr, vowel=vowel, region=region, **row)
            if row["event"] in ("gain", "loss") or row.get("f23_conflict"):
                details.append(record)
            for key in product(("all", snr), ("all", vowel), ("voiced", region)):
                cuts[key].append(record)


def summarize_events(rows, counts, label):
    events = Counter(r["event"] for r in rows)
    if (len(rows) != counts.frames or events["gain"] != counts.gains
            or events["loss"] != counts.losses or events["gain"]+events["kept"] != counts.joint100
            or events["omitted"] != counts.frames-counts.detected):
        raise ArithmeticError("Joint accounting mismatch")
    out = dict(**label, frames=len(rows), **{s: events[s] for s in (*STATES, "omitted")})
    for event in ("gain", "loss"):
        subset = [r for r in rows if r["event"] == event]
        out[event+"_configs"] = len({r["config"] for r in subset})
        for dp in STATES:
            out[event+"_dp_"+dp] = sum(r["dp_event"] == dp for r in subset)
        for stage in ("local", "dp"):
            out[event+"_"+stage+"_same"] = sum(r[stage+"_changed"] == "none" for r in subset)
        failed = "base_failed" if event == "gain" else "d_failed"
        for pattern in ("F1", "F2", "F3", "F1+F2", "F1+F3", "F2+F3", "F1+F2+F3"):
            out[event+"_"+pattern] = sum(r[failed] == pattern for r in subset)
    for role, other in (("F2", "F3"), ("F3", "F2")):
        conflict = [r for r in rows if r.get(role+"_state") == "gain"
                    and r[other+"_state"] == "loss"]
        out[role+"_wins_"+other+"_loses"] = len(conflict)
        out[role+"_wins_feasible"] = sum(r["f23_feasible"] for r in conflict)
        out[role+"_wins_"+other+"_still_misses"] = sum(
            r.get(role+"_state") == "gain" and r[other+"_state"] == "miss" for r in rows)
    return out


def summarize_errors(rows, counts, label, role, control, variant, expected_delta):
    buckets = defaultdict(Counter)
    for row in rows:
        if row["event"] != "omitted":
            buckets[row[role+"_state"]].update(error_counts(row, role))
    if (sum(x["frames"] for x in buckets.values()) != counts.detected
            or buckets["gain"]["frames"] != variant["gains"]
            or buckets["loss"]["frames"] != variant["losses"]
            or buckets["kept"]["frames"]+buckets["loss"]["frames"] != control["hits"]
            or abs(sum(x["error_delta"] for x in buckets.values())-expected_delta) > 1e-6):
        raise ArithmeticError("Role accounting mismatch")
    for state in STATES:
        c = buckets[state]
        if c["improved"]+c["unchanged"]+c["worse"] != c["frames"]:
            raise ArithmeticError("Unclassified errors")
        yield dict(**label, role=role, state=state, detected=counts.detected,
                   **{k: c[k] for k in ("frames", "improved", "worse", "unchanged", "joint_changes")},
                   reduced_hz=round(c["reduced_hz"], 6), added_hz=round(c["added_hz"], 6),
                   mean_delta=round(c["error_delta"]/c["frames"], 6) if c["frames"] else "",
                   mae_contribution=round(c["error_delta"]/counts.detected, 6))


def tables(cuts, details, groups, roles):
    events, errors = [], []
    for key, rows in cuts.items():
        label = dict(zip(("snr", "vowel", "region"), key, strict=True))
        a, b = key+("4.5",), key+("D",)
        before, after = groups[a], groups[b]
        events.append(summarize_events(rows, after, label))
        for i, role in enumerate(ROLES, 1):
            delta = getattr(after, f"error{i}")-getattr(before, f"error{i}")
            errors.extend(summarize_errors(rows, after, label, role,
                                           roles[a+(role,)], roles[b+(role,)], delta))
    changed = [r for r in details if r["event"] in ("gain", "loss")]
    conflicts = [r for r in details if r["f23_conflict"]]
    if (len(events) != 72 or Counter(r["event"] for r in changed) != {"gain": 138, "loss": 137}
            or len({(r["config"], r["snr"], r["frame"]) for r in details}) != len(details)
            or any(r["event"] != "miss" for r in conflicts)):
        raise ArithmeticError("Unexpected panel or overlapping outcomes")
    return dict(events=events, errors=errors, changes=changed, conflicts=conflicts)


def run(output):
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    verify()
    groups, roles, wins = defaultdict(prior.Totals), defaultdict(Counter), Counter()
    cuts, details = defaultdict(list), []
    expected = product(prior.conditions(), prior.SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(prior.stimuli(), expected, strict=True)):
        if key != (condition, level):
            raise ValueError("Unexpected conditions")
        times, series = prior.infer(audio)
        base, variant, pools = reconstruct(audio, times, series)
        regions = prior.masks(times)
        ref = condition.reference(times)
        snr = str(level or "clean")
        prior.collect(groups, roles, wins, condition, snr, regions, ref, series)
        collect(cuts, details, i//len(prior.SNR)+1, condition.vowel, snr, regions,
                ref, base, variant, pools)
        if (i+1) % 120 == 0:
            print(f"Processed {i+1} stimuli", flush=True)
    validate_previous(groups, roles, wins)
    results = tables(cuts, details, groups, roles)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results.items():
        if rows:
            prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
