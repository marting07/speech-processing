"""4.3.6 paired evaluation against the frozen B predictions and reader closures."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_uno_b_errors import LOCK
from scripts.benchmark_uno_adaptive import contains, mid, overlap
from scripts.validate_uno_b import inputs, predict, verified, verify_code, write_csv
from signal_lab.uno_b_trace import gate
from signal_lab.uno_compression import METHODS, compare


def status(c, target):
    if c is None:
        return "missing"
    if contains(c, target):
        return "hit"
    return "early" if c.center < target[0] else "late"


def classify(trace, base, target):
    direction = status(base, target)
    if direction in ("hit", "missing"):
        return direction
    valid = gate(trace, (trace.centers >= target[0]) & (trace.centers < target[1]))
    return direction if valid == "eligible" else valid


def summarize(decisions, refs, label):
    pairs = [(d, r) for d, r in zip(decisions, refs, strict=True) if "u" in r]
    for method in METHODS:
        offsets, overlaps = [], []
        counts = dict(retained=0, gained=0, lost=0, early=0, late=0, missing=0,
                      nasal_refs=0, in_n=0, late_to_early=0)
        for d, r in pairs:
            c = d[method]
            old = status(d["B"], r["u"])
            new = status(c, r["u"])
            counts["retained"] += int(old == new == "hit")
            counts["gained"] += int(old != "hit" and new == "hit")
            counts["lost"] += int(old == "hit" and new != "hit")
            counts["late_to_early"] += int(old == "late" and new == "early")
            counts["nasal_refs"] += int("n" in r)
            counts["in_n"] += int(contains(c, r.get("n")))
            if new != "hit":
                counts[new] += 1
            if c is not None and d["B"] is not None:
                offsets.append(c.center - sum(r["u"])/2)
                overlaps.append(overlap(c, r["u"]))
        yield dict(group=label, method=method, clips=len(decisions),
                   windows=sum(d[method] is not None for d in decisions),
                   refs=len(pairs), hits=counts["retained"]+counts["gained"], **counts,
                   paired=len(offsets), median_offset_ms=mid(offsets),
                   median_abs_ms=mid([abs(v) for v in offsets]), median_iou=mid(overlaps))


def run(source, secondary, output):
    verify_code()
    if sha256((secondary/"lock.json").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Expected the 4.3.4 secondary closure")
    cases, _, _ = inputs(source)
    baseline = predict(cases)
    traces, decisions = zip(*(compare(x, b["early"])
                              for (_, x), b in zip(cases, baseline, strict=True)))
    groups = verified(secondary, cases)
    categories = [classify(t, d["B"], r["u"]) if "u" in r else "unmarked"
                  for t, d, r in zip(traces, decisions, groups["zoom"], strict=True)]
    expected = dict(hit=14, late=9, early=1, periodicity=1, unmarked=5)
    if any(categories.count(k) != n for k, n in expected.items()):
        raise ValueError("Cannot reproduce 4.3.5 error categories")
    rows = [row for name, refs in groups.items() for row in summarize(decisions, refs, name)]
    details = []
    for i, (d, r, category) in enumerate(zip(decisions, groups["zoom"], categories, strict=True), 1):
        item = dict(case=f"U{i:02}", baseline_category=category)
        for method, c in d.items():
            item[method+"_ms"] = c.center if c else None
            item[method+"_status"] = status(c, r["u"]) if "u" in r else ""
        details.append(item)
    output.mkdir(mode=0o700, exist_ok=False)
    write_csv(output/"detail.csv", details)
    write_csv(output/"summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "secondary", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
