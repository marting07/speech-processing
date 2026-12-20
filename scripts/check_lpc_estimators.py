"""Independent checks on saved 4.10 observations, not on the fitting code."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("detected", "available", "viable", "local_f3", "dp_f3",
           "final_f1", "final_f2", "final_f3", "final_joint")
FORMANTS = ("f1", "f2", "f3")


def read(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def source_key(r):
    return r["config"], r["draw"], r["seed"], r["bank"], r["frame"]


def check(folder):
    offers = defaultdict(set)
    for r in read(ROOT/"docs"/"formant_zoom_paths_498.csv"):
        for k in range(1, 5):
            offers[source_key(r)].add(k if r["state"+str(k)] == "accepted" else -k)
    if len(offers) != 5760:
        raise ValueError("Incomplete low-noise archive")
    counts = defaultdict(Counter)
    seen = set()
    low = blocked = 0
    for r in read(folder/"frames.csv"):
        step = int(r["step"])
        selector = r["selector"]
        bank = r["bank"]
        key = (*source_key(r), r["level"], step, selector)
        if key in seen:
            raise ValueError("Duplicate record")
        seen.add(key)
        metrics = {name: int(r[name]) for name in METRICS}
        if bank in ("LPC-B", "LPC-C") and 0 < step < 32:
            states = offers.get(source_key(r), set())
            if step not in states and -step not in states:
                raise ValueError("Low-noise key mismatch")
            if step not in states and metrics["available"]:
                raise ValueError("F3 available without a candidate")
            low += 1
            blocked += int(step in states and not metrics["available"])
        for f in FORMANTS:
            error = r["error_"+f]
            if bool(error) != bool(metrics["detected"]) or (error and not 0 <= float(error) < 4000):
                raise ValueError("Invalid error or missing detection")
            if int(bool(error) and float(error) <= 100) != metrics["final_"+f]:
                raise ValueError("Inconsistent hit")
        if metrics["final_joint"] != min(metrics["final_"+f] for f in FORMANTS):
            raise ValueError("Inconsistent joint hit")
        metrics["n"] = 1
        for split, config in ((r["split"], r["config"]), (r["split"], "all"), ("all", "all")):
            counts[split, config, r["level"], step, selector, bank].update(metrics)
    if len(seen) != 245952 or low != 46080:
        raise ValueError("Incomplete frame table")

    def summary_key(r, field):
        return (r["split"], r["config"], r["level"], int(r["step"]), r["selector"], r[field])

    pending = set(counts)
    for r in read(folder/"summary.csv"):
        key = summary_key(r, "bank")
        pending.remove(key)
        if any(int(r[m]) != v for m, v in counts[key].items()):
            raise ValueError("Summary mismatch")
    if pending:
        raise ValueError("Missing summary")
    pairs = set()
    for r in read(folder/"paired.csv"):
        key = summary_key(r, "bank")
        other = summary_key(r, "control")
        if (key, other) in pairs:
            raise ValueError("Duplicate pair")
        pairs.add((key, other))
        for m in METRICS:
            diff = counts[key][m]-counts[other][m]
            if diff != int(r[m]) or diff != int(r[m+"_gain"])-int(r[m+"_loss"]):
                raise ValueError("Inconsistent paired delta")
    if len(pairs) != 5184:
        raise ValueError("Missing paired comparison")
    print(f"{len(seen)} frames; {len(counts)} summaries; {len(pairs)} pairs; "
          f"{low} low-noise checks, {blocked} candidate-only rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
