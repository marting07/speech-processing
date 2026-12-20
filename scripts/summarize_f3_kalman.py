"""4.10.2: aggregate matched Kalman passes without dropping missed detections."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_kalman as replay
from signal_lab.f3_kalman import BANKS, FILTER, partition

MEANS = ("dp_bw", "R", "gain", "past", "future", "abs_innovation",
         *(f"{stage}_{what}" for stage in FILTER for what in ("error", "mae")),
         "direct_shift", "back_shift", "guard_shift")
KEYS = ("split", "level", "step", "selector", "onset", "region", "subset")


def parse(row):
    r = dict(row)
    for name in ("detected", *FILTER, "fallback", "past", "future", "shared_past", "shared_future"):
        if r[name] != "":
            r[name] = int(r[name])
    for name in ("dp_bw", "R", "gain", "innovation", "common_error", "swapped_error",
                 *(stage+"_error" for stage in FILTER)):
        if r[name] != "":
            r[name] = float(r[name])
    for stage in FILTER:
        error = r[stage+"_error"]
        if (error != "") != bool(r["detected"]) or int(error != "" and abs(error) <= 100) != r[stage]:
            raise ValueError("Inconsistent signed error")
    return r


def metrics(r):
    result = {k: r[k] for k in ("detected", *FILTER, "fallback")}
    for first, last in zip(FILTER[:-1], FILTER[1:], strict=True):
        result[last+"_recover"] = int(r[first] < r[last])
        result[last+"_drop"] = int(r[first] > r[last])
    if r["detected"]:
        result.update(past=r["past"], future=r["future"],
                      start=int(not r["past"]), end=int(not r["future"]),
                      singleton=int(not r["past"] and not r["future"]),
                      updates=int(bool(r["past"])), dp_bw=r["dp_bw"], R=r["R"],
                      floor=int(r["R"] == 100), ceiling=int(r["R"] == 14400),
                      direct_shift=r["forward_error"]-r["dp_error"],
                      back_shift=r["backward_error"]-r["forward_error"],
                      guard_shift=r["final_error"]-r["backward_error"])
        if r["past"]:
            result.update(gain=r["gain"], abs_innovation=abs(r["innovation"]))
        for stage in FILTER:
            error = r[stage+"_error"]
            result[stage+"_error"] = error
            result[stage+"_mae"] = abs(error)
        for edge in ("left", "right"):
            reason = r[edge]
            result[edge+"_jump"] = int("F" in reason)
            result[edge+"_gap"] = int(reason == "gap")
    return result


def groups(b, e):
    prefix = b["split"], b["level"], b["step"], b["selector"]
    yield *prefix, "all", "all", "all"
    for region in ("all", b["frame"], "8-10" if int(b["frame"]) <= 10 else "11-13"):
        yield *prefix, b["onset"], region, "all"
        if b["dp"] and e["dp"] and b["final"] != e["final"]:
            yield *prefix, b["onset"], region, "E_kept" if e["final"] else "Burg_kept"


def summarize(rows):
    tables = defaultdict(Counter)
    stats = defaultdict(Counter)
    seen = set()
    stream = iter(rows)
    for old, new in zip(stream, stream, strict=True):
        b, e = parse(old), parse(new)
        key = tuple(b[k] for k in replay.FIELDS[:-1])
        if (key in seen or (b["bank"], e["bank"]) != BANKS or
                any(b[k] != e[k] for k in (*replay.FIELDS[:-1], "onset", "length", "target",
                                           "shared_past", "shared_future"))):
            raise ValueError("Unpaired observations")
        seen.add(key)
        part = partition(b, e)
        part.update(n=1, **{stage: e[stage]-b[stage] for stage in FILTER})
        if part["shared"]:
            part.update(different_start=int(b["past"] != e["past"]),
                        different_stop=int(b["future"] != e["future"]),
                        different_span=int((b["past"], b["future"]) != (e["past"], e["future"])))
        scores = [metrics(r) for r in (b, e)]
        for group in groups(b, e):
            tables[group].update(part)
            for bank, score in zip(BANKS, scores, strict=True):
                stats[group, bank].update(score)
    if len(seen) != 35136:
        raise ValueError("Incomplete replay")

    stages, pairs = [], []
    for group, counts in sorted(tables.items()):
        label = dict(zip(KEYS, group, strict=True))
        if sum(counts[k] for k in ("unpaired", "context", "widths", "receiver")) != counts["final"]:
            raise ArithmeticError("Unbalanced common-interval effects")
        pairs.append(dict(**label, **counts))
        for k in ("different_start", "different_stop", "different_span"):
            pairs[-1].setdefault(k, 0)
        for bank in BANKS:
            data = stats[group, bank]
            for first, last in zip(FILTER[:-1], FILTER[1:], strict=True):
                if data[last]-data[first] != data[last+"_recover"]-data[last+"_drop"]:
                    raise ArithmeticError("Unbalanced Kalman stages")
            row = dict(**label, bank=bank, n=counts["n"])
            for k in ("detected", *FILTER, "fallback", "start", "end", "singleton", "updates",
                      "floor", "ceiling", "left_jump", "left_gap", "right_jump", "right_gap",
                      *(s+"_"+mode for s in FILTER[1:] for mode in ("recover", "drop"))):
                row[k] = data[k]
            for k in MEANS:
                denom = data["updates" if k in ("gain", "abs_innovation") else "detected"]
                row["mean_"+k] = data[k]/denom if denom else ""
            stages.append(row)
    return stages, pairs


def run(folder):
    replay.verify()
    with (folder/"frames.csv").open(newline="") as stream:
        stages, pairs = summarize(csv.DictReader(stream))
    for name, records in (("stages", stages), ("paired", pairs)):
        replay.benchmark.baseline.prior.write_csv(folder/f"{name}.csv", records)
    print(f"{len(stages)} stage summaries, {len(pairs)} paired groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
