"""Summarize isolated F3 cuts without double-counting boundary observations."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_formant_history import EVENTS, band, prior, verify


def aggregate(edges):
    groups = defaultdict(list)
    seen = set()
    for row in edges:
        if band(float(row["z"])) != row["band"]:
            raise ValueError("Inconsistent innovation band")
        if row["edge_f2"]:
            key = tuple(row[k] for k in ("path", "config", "snr", "edge"))
            if key in seen or row["side"] != "after":
                raise ValueError("Duplicate or misplaced boundary")
            seen.add(key)
        for cohort in ("panel", "i10_transition"):
            if cohort != "panel" and (row["vowel"], row["snr"], row["region"]) != ("i", "10", "transition"):
                continue
            for level in ("all", row["band"]):
                groups[row["path"], cohort, row["side"], level].append(row)
    result = []
    for (path, cohort, side, level), rows in sorted(groups.items()):
        borders = [r for r in rows if r["edge_f2"]]
        n = sum(int(r["frames"]) for r in rows)
        counts = dict(path=path, cohort=cohort, side=side, band=level,
                      cuts=len({(r["config"], r["snr"], r["edge"]) for r in rows}),
                      frame_pairs=n, border_n=len(borders))
        for prefix in ("f2", "joint"):
            totals = {prefix+"_"+e: sum(int(r[prefix+"_"+e]) for r in rows) for e in EVENTS}
            if sum(totals.values()) != n:
                raise ArithmeticError("Incomplete cut/frame counts")
            counts.update(totals)
        counts["mae_delta"] = round(sum(float(r["error_change"]) for r in rows)/n, 6)
        for prefix in ("edge_filtered", "edge_f2"):
            totals = Counter(r[prefix] for r in borders)
            if not totals.keys() <= set(EVENTS):
                raise ValueError("Unknown border event")
            counts.update({prefix+"_"+e: totals[e] for e in EVENTS})
        for k in ("dp", "prediction", "filtered", "edge_shared", "edge_joined"):
            errors = [abs(float(r[k])-float(r["edge_ref"])) for r in borders]
            counts["border_mae_"+k] = round(sum(errors)/len(errors), 6) if errors else ""
        for e in EVENTS:
            z = [float(r["z"]) for r in borders if r["edge_f2"] == e]
            counts["median_z_"+e] = round(median(z), 6) if z else ""
        result.append(counts)
    return result


def run(source, output):
    verify()
    with source.open(newline="") as stream:
        rows = aggregate(csv.DictReader(stream))
    prior.write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edges", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.edges, args.output)
