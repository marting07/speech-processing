"""Audit the sealed development panel. Never treat an unlabelled clip as a miss."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_vowels_437 import (COUNT, METHODS, WORDS, centers, digest, panel,
                                        seal, verify_model, write_csv)

FREEZE = "5fdf9b01967f2675f0bc0b1ce751b109c9c77302ddd47d91fa053d512a104b5b"
VOWELS = tuple(WORDS.values())


def read_panel(folder):
    verify_model()
    if digest(folder/"freeze.json") != FREEZE:
        raise ValueError("Panel is not the original 4.3.7 freeze")
    lock = json.loads((folder/"freeze.json").read_text())
    if seal(folder, lock["panel"]) != lock:
        raise ValueError("Altered predictions, guide or plates")
    with (folder/"centers.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {row["case"]: dict(vowel=row["vowel"],
                              **{m: int(row[m]) if row[m] else None for m in METHODS})
            for row in rows}


def replay(folder, rows):
    cases, signature = panel(ROOT/"mswc_microset/es")
    if signature != json.loads((folder/"freeze.json").read_text())["panel"]:
        raise ValueError("Different corpus or ID selection")
    expected = {k: dict(vowel=WORDS[w], **{m: v if v != "" else None
                                          for m, v in centers(x).items()}) for k, w, x in cases}
    if rows != expected or len(rows) != COUNT*len(VOWELS):
        raise ValueError("Frozen predictions do not reproduce")


def parse(raw, expected):
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    if reader.fieldnames != ["case", "start_ms", "end_ms", "status"]:
        raise ValueError("Invalid temporal sheet header")
    marks = {}
    for line, row in enumerate(reader, 2):
        key, start, end = row["case"], row["start_ms"], row["end_ms"]
        if key not in expected or key in marks or None in row or None in row.values():
            raise ValueError(f"Unexpected or repeated row {line}")
        if row["status"] in ("absent", "unclear") and not start and not end:
            marks[key] = None
        elif (row["status"] == "marked" and start.isdecimal() and end.isdecimal()
              and 0 <= int(start) < int(end) <= 1000):
            marks[key] = (int(start), int(end))
        else:
            raise ValueError(f"Invalid status or interval on row {line}")
    if set(marks) != set(expected):
        raise ValueError("Incomplete reader sheet")
    return marks


def shared(a, b):
    if a and b:
        lo, hi = max(a[0], b[0]), min(a[1], b[1])
        if 2*(hi-lo) >= max(a[1], b[1])-min(a[0], b[0]):
            return lo, hi
    return None


def readings(folder, rows):
    data = [(folder/filename).read_bytes() for filename in ("a.csv", "b.csv")]
    a, b = (parse(raw, rows) for raw in data)
    if a == b:
        raise ValueError("Identical annotations")
    lock = dict(freeze=FREEZE, readers=[sha256(raw).hexdigest() for raw in data])
    return lock, {"reader_a": a, "reader_b": b,
                  "consensus": {k: shared(a[k], b[k]) for k in rows}}


def groups(rows):
    for name in ("all", *VOWELS, "non_u"):
        yield name, [k for k, r in rows.items() if name == "all" or r["vowel"] == name
                     or (name == "non_u" and r["vowel"] != "u")]


def mid(values):
    return round(median(values), 4) if values else ""


def coverage(rows):
    for group, keys in groups(rows):
        for m in METHODS:
            shifts = [rows[k][m]-rows[k]["B"] for k in keys if rows[k][m] is not None]
            yield dict(group=group, method=m, clips=len(keys), windows=len(shifts),
                       earlier=sum(d < 0 for d in shifts), later=sum(d > 0 for d in shifts),
                       median_shift_ms=mid(shifts),
                       b2_b3_differ=sum(rows[k]["B2"] != rows[k]["B3"] for k in keys))


def hit(c, ref):
    return c is not None and ref[0] <= c < ref[1]


def evaluate(rows, marks):
    for label, sheet in marks.items():
        for name, keys in groups(rows):
            refs = [k for k in keys if sheet[k] is not None]
            for method in METHODS:
                gained = lost = early = late = missing = hits = 0
                errors, overlaps = [], []
                for k in refs:
                    lo, hi = sheet[k]
                    c = rows[k][method]
                    old, new = hit(rows[k]["B"], sheet[k]), hit(c, sheet[k])
                    hits += int(new)
                    gained += int(new and not old)
                    lost += int(old and not new)
                    if c is None:
                        missing += 1
                        continue
                    early += int(c < lo)
                    late += int(c >= hi)
                    if rows[k]["B"] is not None:
                        errors.append(abs(c-(lo+hi)/2))
                        overlaps.append(max(0, min(c+35, hi)-max(c-35, lo)) /
                                        (max(c+35, hi)-min(c-35, lo)))
                yield dict(sheet=label, group=name, method=method, clips=len(keys),
                           refs=len(refs), hits=hits, gained=gained, lost=lost,
                           early=early, late=late, missing=missing, paired=len(errors),
                           median_abs_ms=mid(errors), median_iou=mid(overlaps),
                           b2_only=sum(hit(rows[k]["B2"], sheet[k]) and
                                       not hit(rows[k]["B3"], sheet[k]) for k in refs),
                           b3_only=sum(hit(rows[k]["B3"], sheet[k]) and
                                       not hit(rows[k]["B2"], sheet[k]) for k in refs))


def macro(results):
    for sheet in ("consensus", "reader_a", "reader_b"):
        for m in METHODS:
            rates = [r["hits"]/r["refs"] for r in results if r["method"] == m and
                     r["sheet"] == sheet and r["group"] in VOWELS and r["refs"]]
            yield dict(sheet=sheet, method=m, vowels=len(rates),
                       macro_pct=round(100*mean(rates), 2) if len(rates) == 5 else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("coverage", "lock", "score"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--readers", type=Path)
    args = parser.parse_args()
    rows = read_panel(args.folder)
    if args.action == "coverage":
        replay(args.folder, rows)
        write_csv(args.destination, list(coverage(rows)))
        return
    if not args.readers:
        parser.error("--readers is required for lock and score")
    lock, marks = readings(args.readers, rows)
    if args.action == "lock":
        with args.destination.open("x") as stream:
            json.dump(lock, stream, indent=2)
        return
    if lock != json.loads((args.readers/"lock.json").read_text()):
        raise ValueError("Closed reader sheets have changed")
    results = list(evaluate(rows, marks))
    args.destination.mkdir(mode=0o700)
    write_csv(args.destination/"accuracy.csv", results)
    write_csv(args.destination/"macro.csv", list(macro(results)))


if __name__ == "__main__":
    main()
