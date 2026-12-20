"""4.3.3: paired evaluation of first-vowel windows on frozen development data."""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_uno_timing import inputs
from scripts.vowel_agreement import consensus
from signal_lab.uno_adaptive import METHODS, check_baseline, localize


def interval(reading):
    return (reading.start, reading.end) if reading else None


def contains(c, ref):
    return c is not None and ref is not None and ref[0] <= c.center < ref[1]


def overlap(c, ref):
    shared = max(0, min(c.end, ref[1])-max(c.start, ref[0]))
    return shared / (max(c.end, ref[1])-min(c.start, ref[0]))


def mid(values):
    return round(median(values), 4) if values else ""


def aggregate(predictions, references, label):
    if len(predictions) != len(references):
        raise ValueError("Expected one reference record per clip")
    for method in METHODS:
        selected = [p[method] for p in predictions if p[method] is not None]
        available = [(p["original"], p[method], ref) for p, ref in zip(predictions, references)
                     if ref.get("u") is not None]
        gains = losses = hits = missing = early = late = nasal = final = 0
        delta, absolute, iou = [], [], []
        for base, c, ref in available:
            target = ref["u"]
            old, new = contains(base, target), contains(c, target)
            hits += int(new)
            gains += int(new and not old)
            losses += int(old and not new)
            if c is None:
                missing += 1
                continue
            early += int(c.center < target[0])
            late += int(c.center >= target[1])
            nasal += int(not new and contains(c, ref.get("n")))
            final += int(not new and contains(c, ref.get("o")))
            if base is not None:
                offset = c.center - sum(target)/2
                delta.append(offset)
                absolute.append(abs(offset))
                iou.append(overlap(c, target))
        row = dict(group=label, method=method, clips=len(predictions), windows=len(selected),
                   **{f"ms{d}": sum(c.end-c.start == d for c in selected) for d in (50, 60, 70)},
                   refs=len(available), hits=hits, gained=gains, lost=losses, missing=missing,
                   early=early, late=late, paired=len(delta), median_offset_ms=mid(delta),
                   median_abs_ms=mid(absolute), median_iou=mid(iou))
        for key, count in (("n", nasal), ("o", final)):
            marked = sum(r.get(key) is not None for _, _, r in available)
            row[f"refs_{key}"] = marked
            row[f"miss_in_{key}"] = count if marked else ""
        yield row


def evaluate(source, extra=None):
    uno, a, b = inputs(source)
    predictions = []
    for _, x in uno:
        result = localize(x)
        check_baseline(x, result)
        predictions.append(result)
    groups = {
        "consensus": [{"u": interval(consensus(a[k], b[k]))} for k, _ in uno],
        "reader_a": [{"u": interval(a[k])} for k, _ in uno],
        "reader_b": [{"u": interval(b[k])} for k, _ in uno],
    }
    if extra is not None:
        from scripts.uno_secondary import verified
        groups.update(verified(extra, uno))
    return [row for label, refs in groups.items() for row in aggregate(predictions, refs, label)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--secondary", type=Path)
    args = parser.parse_args()
    rows = evaluate(args.source, args.secondary)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
