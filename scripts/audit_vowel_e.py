"""4.4.1: replay 4.4 and audit the ten pre-existing development contrasts."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_adaptive_vowels import FIVE_LOCK, UNO_LOCK, contains
from scripts.prepare_vowels_437 import digest, panel
from scripts.score_vowels_437 import read_panel, readings
from scripts.validate_uno_b import inputs, verified, write_csv
from signal_lab.adaptive_vowels import METHODS, locate
from signal_lab.vowel_e_trace import contrast, trace

MANIFEST = "74e6d73ef20d493902b1b6d02205577563ea6f724c48d0484923068092f1654e"
CENTERS = "020b93438f5f2657030103270e4b1d2b0e659084d9cee32e7e28b7675e4fbcb1"


def verify_freeze(root):
    manifest = ROOT/"docs/vowels_e_441.sha256"
    centers = root/"private_vowels_44/run/centers.csv"
    if digest(manifest) != MANIFEST or digest(centers) != CENTERS:
        raise ValueError("Unexpected 4.4 freeze")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(ROOT/name) != expected:
            raise ValueError(f"Frozen file changed: {name}")
    with centers.open(newline="") as stream:
        return list(csv.DictReader(stream))


def development(root):
    secondary = root/"private_uno_434/secondary"
    folder = root/"private_vowels_437"
    readers = folder/"readers"
    if digest(secondary/"lock.json") != UNO_LOCK or digest(readers/"lock.json") != FIVE_LOCK:
        raise ValueError("Changed reader locks")
    cases, _, _ = inputs(root/"private_vowels_431")
    refs = verified(secondary, cases)
    for j, (_, x) in enumerate(cases):
        marks = refs["zoom"][j]
        yield ("uno", j+1, "uno", x, marks.get("u"), refs["zoom_a"][j].get("u"),
               refs["zoom_b"][j].get("u"), marks)

    frozen = read_panel(folder/"panel")
    cases, signature = panel(ROOT/"mswc_microset/es")
    if signature != json.loads((folder/"panel/freeze.json").read_text())["panel"]:
        raise ValueError("Different development panel")
    lock, refs = readings(readers, frozen)
    if lock != json.loads((readers/"lock.json").read_text()):
        raise ValueError("Changed five-vowel readings")
    for j, (key, word, x) in enumerate(cases, 1):
        yield ("five", j, word, x, refs["consensus"][key], refs["reader_a"][key],
               refs["reader_b"][key], {})


def target(word, decisions, ref):
    if ref is None:
        return False
    hits = {m for m in ("B", "B2", "B3") if contains(decisions[m], ref)}
    return ((word == "uno" and hits == {"B2", "B3"}) or
            (word in ("tres", "vida") and hits == {"B"}))


def coverage(window, bounds):
    if bounds is None:
        return None
    if window is None:
        return "missing"
    if contains(window, bounds):
        return "hit"
    lo, hi = bounds
    shared = min(window.end, hi)-max(window.start, lo)
    if shared <= 0:
        return "disjoint"
    return "full" if shared == hi-lo else "partial"


def audit(cases, frozen):
    rows = []
    reports = []
    for record, expected in zip(cases, frozen, strict=True):
        cohort, j, word, x, ref, a, b, marks = record
        decisions = locate(x)
        centers = {m: c.center if c else None for m, c in decisions.items()}
        if (expected["panel"] != cohort or expected["index"] != str(j) or
                any(expected[m] != str(centers[m] or "") for m in METHODS)):
            raise ValueError("Cannot reproduce 4.4 centers")
        e = decisions["E"]
        grid, terms = trace(x, e)
        reports.append((cohort, coverage(e, ref), len(grid)))
        if not target(word, decisions, ref):
            continue
        pair = contrast(grid, ref)
        hit = contains(e, ref)
        if e.center != pair["inside_ms" if hit else "outside_ms"]:
            raise ValueError("Inconsistent E pair")
        other = {}
        for sound in "no":
            bounds = marks.get(sound)
            other[sound+"_start_offset"] = e.center-bounds[0] if bounds else None
            other[sound+"_overlap"] = (max(0, min(e.end, bounds[1])-max(e.start, bounds[0]))
                                       if bounds else None)
        rows.append(dict(panel=cohort, index=j, word=word, hit=hit, **centers, **other,
                         start_ms=ref[0], end_ms=ref[1], **terms, **pair,
                         region=next((s for s in "uno" if contains(e, marks.get(s))), ""),
                         **{f"{m}_{name}": contains(decisions[m], bounds)
                            for name, bounds in (("a", a), ("b", b)) for m in ("B", "E")},
                         a_start_offset=e.center-a[0], b_start_offset=e.center-b[0],
                         a_end_offset=e.center-a[1], b_end_offset=e.center-b[1]))
    counts = Counter((r["panel"], r["word"], r["hit"]) for r in rows)
    if counts != {("uno", "uno", False): 2, ("uno", "uno", True): 2,
                  ("five", "uno", True): 2, ("five", "tres", True): 2,
                  ("five", "vida", True): 1, ("five", "vida", False): 1}:
        raise ValueError("Unexpected 4.4 objective groups")
    summary = []
    for cohort in ("uno", "five"):
        counts = Counter(outcome for name, outcome, _ in reports if name == cohort)
        summary.append(dict(panel=cohort, clips=sum(counts.values()), no_ref=counts[None],
                            scores=sum(n for name, _, n in reports if name == cohort),
                            **{k: counts[k] for k in ("hit", "missing", "full", "partial",
                                                      "disjoint")}))
    return rows, summary


def run(root, output):
    if output.exists():
        raise FileExistsError("Choose a new private output directory")
    frozen = verify_freeze(root)
    rows, summary = audit(development(root), frozen)
    output.mkdir(mode=0o700)
    write_csv(output/"contrasts.csv", rows)
    write_csv(output/"coverage.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(ROOT/"trained_models", parser.parse_args().output)
