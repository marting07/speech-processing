"""Audit the frozen common-sample MAE and its leave-one-clip-out sensitivity."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_vowel_readings import METHODS, cohort, fingerprint, measure, review


def sensitivity(errors):
    """Count outright wins; ties or fewer than two clips do not produce LOO wins."""
    wins = dict.fromkeys(METHODS, 0)
    if len(errors) > 1:
        for skip in range(len(errors)):
            means = {m: fmean(e[m] for j, e in enumerate(errors) if j != skip)
                     for m in METHODS}
            lowest = min(means.values())
            best = [m for m in METHODS if means[m] == lowest]
            if len(best) == 1:
                wins[best[0]] += 1
    return wins


def audit(records, rows):
    checked = set()
    for vowel in ("all", *"aeiou"):
        group = [r for r in records if vowel == "all" or r[0] == vowel]
        for i in range(3):
            band = f"F{i+1}"
            errors = []
            refs = 0
            for _, a, b, ref, _, points in group:
                if not ref or ref.hz[i] is None:
                    continue
                refs += 1
                if any(points[m] is None for m in METHODS):
                    continue
                target = (a.hz[i] + b.hz[i]) / 2
                errors.append({m: abs(float(points[m][i]) - target) for m in METHODS})
            wins = sensitivity(errors)
            for m in METHODS:
                key = (vowel, band, str(m))
                row = rows[key]
                checked.add(key)
                mae = round(fmean(e[m] for e in errors), 2) if errors else None
                reported = float(row["mae_hz"]) if row["mae_hz"] else None
                if (int(row["references"]), int(row["measured"]), reported) != (refs, len(errors), mae):
                    raise ValueError(f"Common sample mismatch: {key}")
                yield dict(vowel=vowel, formant=band, method=m, measured=len(errors),
                           loo_trials=len(errors) if len(errors) > 1 else 0,
                           loo_unique_wins=wins[m])
    if checked != set(rows):
        raise ValueError("Unexpected rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_folder", type=Path)
    folder = parser.parse_args().private_folder
    cases = list(cohort())
    a, b, lock = review(folder/"a.csv", folder/"b.csv", fingerprint(cases),
                        {key for key, _, _ in cases})
    if lock != json.loads((folder/"lock.json").read_text()):
        raise ValueError("Lock mismatch")
    with (folder/"summary.csv").open(newline="") as stream:
        common = [r for r in csv.DictReader(stream) if r["sample"] == "common"]
    rows = {(r["vowel"], r["formant"], r["method"]): r for r in common}
    if len(rows) != len(common):
        raise ValueError("Duplicate summary row")
    results = list(audit(list(measure(cases, a, b)), rows))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
