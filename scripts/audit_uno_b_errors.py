"""Stage 4.3.5: inspect frozen B errors without selecting or tuning a replacement."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.validate_uno_b import inputs, predict, verified, verify_code
from signal_lab.uno_b_trace import inspect, reconstruct

LOCK = "468e05cf251b194cb601e8d98862347ad02b141833e825f509c6adedc9917213"


def describe(values):
    if not values:
        return None
    return [round(float(x), 4) for x in (min(values), median(values), max(values))]


def characterize(rows):
    nasal = [r for r in rows if "in_n" in r]
    return dict(n=len(rows), duration_ms=describe([r["duration_ms"] for r in rows]),
                admissible=describe([r["admissible"] for r in rows]),
                abs_offset_ms=describe([abs(r["offset_ms"]) for r in rows]),
                overlap_u_ms=describe([r["overlap_u_ms"] for r in rows]),
                no_overlap_u=sum(r["overlap_u_ms"] == 0 for r in rows),
                nasal_refs=len(nasal), in_n=sum(r["in_n"] for r in nasal),
                between_u_n=sum(r["between_u_n"] for r in nasal),
                past_n=sum(r["past_n"] for r in nasal),
                touches_n=sum(r["overlap_n_ms"] > 0 for r in nasal),
                overlap_n_ms=describe([r["overlap_n_ms"] for r in nasal]))


def summarize(rows):
    errors = [r for r in rows if r["direction"] != "hit"]
    controls = [r for r in rows if r["direction"] == "hit" and r["duration_ms"] < 50]
    ranked = [r for r in errors if r["reason"] == "ranking"]
    blocked = [r for r in errors if r["reason"] == "periodicity"]
    terms = ("energy_db", "periodicity_db", "priority_db")
    def factors(subset):
        fields = (*terms, "total_db", "rival_ratio", "rival_rank")
        return dict(n=len(subset),
                    advantage={k: sum(r[k] > 0 for r in subset) for k in terms},
                    pair_flips_if_equal={k: sum(r["total_db"] - r[k] < -1e-10
                                                for r in subset) for k in terms},
                    **{k: describe([r[k] for r in subset]) for k in fields})

    return dict(references=len(rows), short_misses=sum(r["duration_ms"] < 50 for r in errors),
                reasons=dict(Counter(r["reason"] for r in errors)),
                directions=dict(Counter(r["direction"] for r in errors)),
                outside_both=sum(r["outside_both"] for r in errors),
                boundary_ms=describe([r["boundary_ms"] for r in errors]),
                in_o=sum(r.get("in_o", False) for r in errors),
                o_refs=sum("in_o" in r for r in errors),
                misses=characterize(errors), short_hits=characterize(controls),
                periodicity_block=dict(
                    weakest_ceiling=describe([r["best_min_periodicity"] for r in blocked]),
                    fewest_weak=describe([r["fewest_weak_frames"] for r in blocked]),
                    always_first=sum(r["weak_first"] for r in blocked),
                    always_last=sum(r["weak_last"] for r in blocked)),
                ranking=factors(ranked),
                ranking_late=factors([r for r in ranked if r["direction"] == "late"]),
                ranking_early=factors([r for r in ranked if r["direction"] == "early"]))


def run(source, secondary, output):
    verify_code()
    if sha256((secondary/"lock.json").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Expected the original secondary closure from 4.3.4")
    cases, _, _ = inputs(source)
    predictions = predict(cases)
    traces = [reconstruct(x, p["early"]) for (_, x), p in zip(cases, predictions, strict=True)]
    groups = verified(secondary, cases)
    rows = []
    for i, (trace, refs) in enumerate(zip(traces, groups["zoom"], strict=True)):
        if "u" not in refs:
            continue
        readers = [groups[key][i]["u"] for key in ("zoom_a", "zoom_b")]
        row = inspect(trace, refs, readers)
        rows.append(dict(case=f"U{i+1:02}", **row))
    summary = summarize(rows)
    if (summary["references"] != 25 or summary["directions"] != {"early": 1, "late": 10}
            or summary["misses"]["in_n"] != 4 or summary["in_o"] != 0
            or summary["short_misses"] != 11 or summary["short_hits"]["n"] != 11):
        raise ValueError("Cannot reproduce the frozen 4.3.4 outcomes")
    output.mkdir(mode=0o700, exist_ok=False)
    with (output/"cases.csv").open("x", newline="") as stream:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output/"summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "secondary", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
