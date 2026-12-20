"""Optional 4.3.3 temporal references, never merged into the original annotations."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_uno_timing import inputs
from scripts.vowel_plates import fingerprint

FIELDS = ["case", "onset_quality", "u_start_ms", "u_end_ms", "n_start_ms",
          "n_end_ms", "o_start_ms", "o_end_ms", "notes"]


def parse(raw, expected):
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    if reader.fieldnames != FIELDS:
        raise ValueError("Unexpected temporal sheet header")
    data = {}
    for line, row in enumerate(reader, 2):
        key = row["case"]
        if (key not in expected or key in data or None in row or None in row.values()
                or row["onset_quality"] not in ("visible", "possible_cut", "unclear")):
            raise ValueError(f"Invalid row {line}")
        marks = {}
        last = 0
        for sound in "uno":
            start, end = (row[f"{sound}_{side}_ms"].strip() for side in ("start", "end"))
            if not start and not end:
                if not row["notes"].strip():
                    raise ValueError(f"Missing explanation on row {line}")
                continue
            if not start.isdecimal() or not end.isdecimal() or not last <= int(start) < int(end) <= 1000:
                raise ValueError(f"Invalid or overlapping bounds on row {line}")
            last = int(end)
            marks[sound] = (int(start), last)
        data[key] = marks
    if data.keys() != set(expected):
        raise ValueError("Incomplete temporal sheet")
    return data


def shared(a, b):
    result = {}
    for sound in "uno":
        if sound in a and sound in b:
            x, y = a[sound], b[sound]
            start, end = max(x[0], y[0]), min(x[1], y[1])
            if 2*(end-start) >= max(x[1], y[1])-min(x[0], y[0]):
                result[sound] = (start, end)
    return result


def load(folder, uno):
    codes = [f"U{i:02}" for i in range(1, len(uno)+1)]
    raw = [(folder/file).read_bytes() for file in ("a.csv", "b.csv")]
    a, b = (parse(sheet, codes) for sheet in raw)
    if a == b:
        raise ValueError("Identical sets of temporal marks")
    lock = dict(readers=[sha256(sheet).hexdigest() for sheet in raw],
                cohort=fingerprint([(code, "uno", x) for code, (_, x) in zip(codes, uno)]),
                rule="temporal-intersection-iou>=0.5-v1")
    combined = [shared(a[c], b[c]) for c in codes]
    short = [r if "u" in r and r["u"][1]-r["u"][0] < 50 else {} for r in combined]
    return lock, dict(zoom=combined, zoom_short=short,
                      zoom_a=[a[c] for c in codes], zoom_b=[b[c] for c in codes])


def verified(folder, uno):
    lock, groups = load(folder, uno)
    if lock != json.loads((folder/"lock.json").read_text()):
        raise ValueError("Secondary reference lock mismatch")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("secondary", type=Path)
    args = parser.parse_args()
    cases, _, _ = inputs(args.source)
    archive, _ = load(args.secondary, cases)
    with (args.secondary/"lock.json").open("x") as stream:
        json.dump(archive, stream, indent=2)
        stream.write("\n")
