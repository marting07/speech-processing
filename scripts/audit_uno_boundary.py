"""4.4.5: check /u/ exit coverage first, then compare frozen 10 ms slopes."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import fmean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_vowel_e import development, verify_freeze
from scripts.prepare_vowels_437 import digest
from scripts.validate_uno_b import write_csv
from signal_lab.uno_boundary import classify, contrasts, interior_control, position
from signal_lab.vowel_slopes import TERMS

STEPS = "1db601b6539f4d668c8c55f17674c4eccb11e84900106becbb6063399fc8d603"


def load(root):
    frozen = verify_freeze(root)
    source = root/"private_vowels_444/run/steps.csv"
    if digest(source) != STEPS:
        raise ValueError("Changed 4.4.4 slopes")
    steps = defaultdict(dict)
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["panel"], int(row["index"])
            end = int(row["end_ms"])
            if end in steps[key]:
                raise ValueError("Duplicate step")
            steps[key][end] = row
    cases = []
    for case, expected in zip(development(root), frozen, strict=True):
        panel, index, word, _, ref, a, b, marks = case
        if (panel, str(index)) != (expected["panel"], expected["index"]):
            raise ValueError("Changed ordering")
        if word == "uno":
            cases.append((panel, index, steps[panel, index], ref, a, b, marks.get("n")))
    if Counter(c[0] for c in cases) != {"uno": 30, "five": 12}:
        raise ValueError("Unexpected /u/ cohorts")
    return cases


def inspect(cases):
    rows = []
    for panel, index, steps, ref, a, b, nasal in cases:
        for sheet, bounds in (("agreement", ref), ("reader_a", a), ("reader_b", b)):
            agreed = sheet == "agreement"
            groups = classify(steps, bounds, (a, b) if agreed else None)
            inside, cross = groups["inside"], groups["cross"]
            row = dict(panel=panel, index=index, sheet=sheet, steps=len(steps),
                       marked=int(bounds is not None),
                       marked_no_steps=int(bounds is not None and not steps),
                       inside_steps=len(inside), inside_clips=int(bool(inside)),
                       contained_steps=len(groups["contained"]),
                       discordant_steps=len(groups["discordant"]),
                       exit_by_bounds=sum(position(t, bounds) == "cross" for t in steps),
                       crosses=len(cross), paired=int(bool(cross and inside)),
                       adjacent=int(bool(cross and cross[0]-10 in inside)),
                       nasal_known=None, ends_in_n=None)
            if panel == "uno" and agreed:
                row["nasal_known"] = int(bool(cross and nasal))
                row["ends_in_n"] = int(bool(cross and nasal and nasal[0] <= cross[0] < nasal[1]))
            rows.append((row, groups, steps))
    return rows


def coverage(rows):
    totals = {}
    for row, _, _ in rows:
        key = row["panel"], row["sheet"]
        out = totals.setdefault(key, dict(panel=key[0], sheet=key[1], clips=0))
        out["clips"] += 1
        for name, value in row.items():
            if name not in ("panel", "index", "sheet"):
                out[name] = None if value is None else out.get(name, 0)+value
    return list(totals.values())


def summarize(rows, control=False):
    measure = interior_control if control else contrasts
    modes = ("interior_control",) if control else ("adjacent", "all_inside")
    groups = defaultdict(list)
    for row, labels, steps in rows:
        for item in measure(labels, steps):
            groups[row["panel"], row["sheet"], item["mode"], item["term"]].append(item)
    for panel, sheet in dict.fromkeys((r["panel"], r["sheet"]) for r, _, _ in rows):
        for mode in modes:
            for term in TERMS:
                pairs = groups[panel, sheet, mode, term]
                delta = [r["delta"] for r in pairs]
                yield dict(panel=panel, sheet=sheet, mode=mode, term=term, clips=len(pairs),
                           interior=round(fmean(r["interior"] for r in pairs), 6) if pairs else None,
                           crossing=round(fmean(r["crossing"] for r in pairs), 6) if pairs else None,
                           mean_delta=round(fmean(delta), 6) if pairs else None,
                           median_delta=round(median(delta), 6) if pairs else None,
                           negative_inside=sum(r["interior"] < -1e-12 for r in pairs),
                           negative_crossing=sum(r["crossing"] < -1e-12 for r in pairs),
                           lower=sum(v < 0 for v in delta), equal=delta.count(0),
                           higher=sum(v > 0 for v in delta))


def run(root, output, coverage_only=False):
    if output.exists():
        raise FileExistsError("Choose a new private output directory")
    rows = inspect(load(root))
    output.mkdir(mode=0o700)
    write_csv(output/"coverage.csv", coverage(rows))
    write_csv(output/"counts.csv", [row for row, _, _ in rows])
    if not coverage_only:
        write_csv(output/"slopes.csv", list(summarize(rows)))
        write_csv(output/"control.csv", list(summarize(rows, control=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--coverage-only", action="store_true")
    run(ROOT/"trained_models", **vars(parser.parse_args()))
