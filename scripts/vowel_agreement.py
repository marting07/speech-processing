"""Validate and freeze two independent readings before running any estimator."""
import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.vowel_plates import FIELDS

LIMITS = (100, 150, 200)
RULE = "overlap>=50ms;IoU>=0.5;Hz<=100,150,200;intersection;midpoint-v1"


@dataclass(frozen=True)
class Reading:
    start: int
    end: int
    hz: tuple


def parse(raw, expected):
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    if reader.fieldnames != list(FIELDS):
        raise ValueError("Unexpected annotation header")
    rows = {}
    for line, row in enumerate(reader, 2):
        key = row["case"]
        if key in rows or key not in expected or None in row or None in row.values():
            raise ValueError(f"Invalid or repeated case at line {line}")
        if row["status"] in ("unclear", "absent"):
            if any(row[name] for name in FIELDS[1:-1]):
                raise ValueError("Abstentions must not contain measurements")
            rows[key] = None
            continue
        start, end = int(row["start_ms"]), int(row["end_ms"])
        hz = tuple(int(row[k]) if row[k] else None for k in FIELDS[3:6])
        known = [v for v in hz if v is not None]
        if (row["status"] != "marked" or not 0 <= start <= end - 50 <= 950
                or any(a >= b for a, b in zip([0] + known, known + [4000]))):
            raise ValueError(f"Invalid bounds, status or frequencies at line {line}")
        rows[key] = Reading(start, end, hz)
    if set(rows) != set(expected):
        raise ValueError("Every case needs a reading or an explicit abstention")
    return rows


def consensus(a, b):
    if a is None or b is None:
        return None
    start, end = max(a.start, b.start), min(a.end, b.end)
    union = max(a.end, b.end) - min(a.start, b.start)
    if end - start < 50 or 2 * (end - start) < union:
        return None
    hz = tuple((x + y) / 2 if x and y and abs(x-y) <= tol else None
               for x, y, tol in zip(a.hz, b.hz, LIMITS))
    return Reading(start, end, hz)


def review(first, second, cohort_hash, expected):
    raw = [path.read_bytes() for path in (first, second)]
    a, b = (parse(data, expected) for data in raw)
    if a == b:
        raise ValueError("Identical readings: obtain independent annotations")
    lock = dict(rule=RULE, cohort=cohort_hash,
                readers=[sha256(data).hexdigest() for data in raw])
    return a, b, lock


def freeze(first, second, plates, output):
    expected = {f"V{i:02}" for i in range(1, 51)}
    digest = (plates / "cohort.sha256").read_text().strip()
    if len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
        raise ValueError("Invalid cohort hash")
    _, _, lock = review(first, second, digest, expected)
    with output.open("x") as stream:
        json.dump(lock, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "plates", "output"):
        parser.add_argument(name, type=Path)
    freeze(**vars(parser.parse_args()))
