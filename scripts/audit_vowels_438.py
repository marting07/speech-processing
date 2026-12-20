"""Check 4.3.7 scores using integer-ms sets; write agreement counts only."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_vowels_437 import METHODS, VOWELS, read_panel, readings, write_csv


def intervals(marks):
    """Recompute the half-open intersection without the original shared() helper."""
    a, b = ({k: set(range(*v)) if v else set() for k, v in marks[s].items()}
            for s in ("reader_a", "reader_b"))
    common = {}
    for key in a:
        shared = a[key] & b[key]
        common[key] = shared if 2*len(shared) >= len(a[key] | b[key]) else set()
        ref = marks["consensus"][key]
        if common[key] != (set(range(*ref)) if ref else set()):
            raise ValueError("Reader intersection mismatch")
    return dict(reader_a=a, reader_b=b, consensus=common)


def check(rows, marks, reported):
    sheets = intervals(marks)
    checked = set()
    agreements = []
    for name in ("all", *VOWELS, "non_u"):
        keys = {k for k, r in rows.items() if name == "all" or r["vowel"] == name
                or (name == "non_u" and r["vowel"] != "u")}
        a, b, shared = ({k for k in keys if sheet[k]} for sheet in sheets.values())
        agreements.append(dict(group=name, clips=len(keys), reader_a=len(a), reader_b=len(b),
                               both=len(a & b), discordant=len(a & b)-len(shared),
                               single=len(a ^ b), neither=len(keys - a - b), consensus=len(shared)))
        for label, sheet in sheets.items():
            refs = {k for k in keys if sheet[k]}
            hits = {m: {k for k in refs if rows[k][m] in sheet[k]} for m in METHODS}
            for m in METHODS:
                key = label, name, m
                row = reported[key]
                checked.add(key)
                found = {k for k in refs if rows[k][m] is not None}
                paired = {k for k in found if rows[k]["B"] is not None}
                expected = dict(clips=len(keys), refs=len(refs), hits=len(hits[m]),
                                gained=len(hits[m]-hits["B"]), lost=len(hits["B"]-hits[m]),
                                early=sum(rows[k][m] < min(sheet[k]) for k in found),
                                late=sum(rows[k][m] > max(sheet[k]) for k in found),
                                missing=len(refs-found), paired=len(paired),
                                b2_only=len(hits["B2"]-hits["B3"]),
                                b3_only=len(hits["B3"]-hits["B2"]))
                if any(int(row[field]) != value for field, value in expected.items()):
                    raise ValueError(f"Count mismatch: {key}")
                distances, overlaps = [], []
                for k in paired:
                    center = rows[k][m]
                    window = set(range(center-35, center+35))
                    distances.append(abs(center - (min(sheet[k])+max(sheet[k])+1)/2))
                    overlaps.append(len(window & sheet[k])/len(window | sheet[k]))
                for field, values in (("median_abs_ms", distances), ("median_iou", overlaps)):
                    value = float(row[field]) if row[field] != "" else None
                    if value != (round(median(values), 4) if values else None):
                        raise ValueError(f"Median mismatch: {key}")
    if checked != set(reported):
        raise ValueError("Unexpected score rows")
    return agreements


def audit(panel, readers, accuracy, output):
    rows = read_panel(panel)
    lock, marks = readings(readers, rows)
    if lock != json.loads((readers/"lock.json").read_text()):
        raise ValueError("Altered reader sheets")
    with accuracy.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    index = {(r["sheet"], r["group"], r["method"]): r for r in records}
    if len(index) != len(records):
        raise ValueError("Repeated score row")
    write_csv(output, check(rows, marks, index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "readers", "accuracy", "output"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
