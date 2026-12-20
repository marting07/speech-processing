"""4.4.2: diagnose only the zero-overlap E decisions from sealed development."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_vowel_e import audit, coverage, development, verify_freeze
from scripts.prepare_vowels_437 import digest
from scripts.validate_uno_b import write_csv
from signal_lab.adaptive_vowels import locate
from signal_lab.uno_b_trace import reconstruct
from signal_lab.vowel_disjoint import compare_support, overlap_ms, score_path
from signal_lab.vowel_e_trace import trace

PREVIOUS = {
    "contrasts.csv": "882ef8f1aa5a4f84c72bcaa136684b6a87e819e525d6d29ed7b12f78463b75fb",
    "coverage.csv": "e15f9d35eaf8367672d36197da612f4761c5dd55eede357aed13b13313b48b77",
}


def replay(root):
    frozen = verify_freeze(root)
    previous = root/"private_vowels_441/final"
    for name, expected in PREVIOUS.items():
        if digest(previous/name) != expected:
            raise ValueError("Changed 4.4.1 results")
    cases = list(development(root))
    for name, rows in zip(PREVIOUS, audit(cases, frozen), strict=True):
        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        if sha256(buf.getvalue().encode()).hexdigest() != PREVIOUS[name]:
            raise ValueError("4.4.1 replay differs")
    for case, row in zip(cases, frozen, strict=True):
        ref = case[4]
        if ref and row["E"] and overlap_ms(int(row["E"]), ref) == 0:
            yield case


def details(case):
    cohort, j, word, x, ref, a, b, marks = case
    decisions = locate(x)
    e = decisions["E"]
    grid, terms = trace(x, e)
    search = reconstruct(x, decisions["B"])
    if coverage(e, ref) != "disjoint":
        raise ValueError("Expected a zero-overlap decision")
    c = e.center
    row = dict(panel=cohort, index=j, word=word, duration_ms=ref[1]-ref[0],
               direction="late" if c >= ref[1] else "early",
               gap_ms=max(ref[0]-e.end, e.start-ref[1]), alpha=terms["alpha"],
               reader_a_ms=overlap_ms(c, a), reader_b_ms=overlap_ms(c, b),
               **{m: coverage(w, ref) for m, w in decisions.items()})
    for sound in "no":
        bounds = marks.get(sound)
        row[sound+"_ms"] = overlap_ms(c, bounds) if bounds else None
        row[sound+"_offset_ms"] = c-bounds[0] if bounds else None
    comparisons = [{**row, **r} for r in compare_support(search, grid, c, ref)]
    path = [dict(panel=cohort, index=j, **r) for r in score_path(grid, c, ref)]
    return comparisons, path


def run(root, output):
    if output.exists():
        raise FileExistsError("Choose a new private output directory")
    cases = list(replay(root))
    if Counter(case[0] for case in cases) != {"uno": 2, "five": 1}:
        raise ValueError("Unexpected zero-overlap group")
    rows, paths = [], []
    for case in cases:
        comparisons, path = details(case)
        rows.extend(comparisons)
        paths.extend(path)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    output.mkdir(mode=0o700)
    write_csv(output/"details.csv", [{k: r.get(k) for k in fields} for r in rows])
    write_csv(output/"paths.csv", paths)
    counts = Counter((r["panel"], r["region"], r["reason"]) for r in rows)
    write_csv(output/"summary.csv", [
        dict(panel=p, region=g, reason=reason, clips=n)
        for (p, g, reason), n in sorted(counts.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(ROOT/"trained_models", parser.parse_args().output)
