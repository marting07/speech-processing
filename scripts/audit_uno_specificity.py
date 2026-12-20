"""4.4.8: fixed-band specificity across annotated transitions and within-region controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_uno_bands import load
from scripts.audit_vowel_e import FIVE_LOCK, read_panel, readings as vowel_readings
from scripts.prepare_uno_specificity import cases, digest, readings, write_csv
from signal_lab.uno_specificity import MODES, WIDTHS, measure, pairs

SHEETS = ("agreement", "reader_a", "reader_b")
TARGETS = {"uno": "un", "canción": "an", "dos": "os"}
SEAL = "1f164c5ea2b8217468fd719185e43475f48329115e3258a9374eb1c64803a425"
READERS = "f180190150b8de21de38d564b5fbd4d4af072d3f92ce09c8a8f4b17631c207bb"


def panels(folder):
    if digest(folder/"readers.json") != READERS:
        raise ValueError("Not the frozen 4.4.8 readings")
    data = cases()
    lock, consonants = readings(folder, {k for k, _, _ in data})
    if lock["seal"] != SEAL or lock != json.loads((folder/"readers.json").read_text()):
        raise ValueError("Changed 4.4.8 closure")
    root = ROOT/"trained_models"
    old = root/"private_vowels_437"
    readers = old/"readers"
    if digest(readers/"lock.json") != FIVE_LOCK:
        raise ValueError("Changed vowel lock")
    prior, vowels = vowel_readings(readers, read_panel(old/"panel"))
    if prior != json.loads((readers/"lock.json").read_text()):
        raise ValueError("Changed vowel readings")

    groups = defaultdict(list)
    for key, word, x in data:
        for sheet, target in zip(SHEETS, consonants[key], strict=True):
            source = vowels["consensus" if sheet == "agreement" else sheet][key]
            groups["five", TARGETS[word], sheet].append((x, source, target))
    for x, *marks in load(root):
        for sheet, row in zip(SHEETS, marks, strict=True):
            for label in ("un", "no"):
                groups["initial", label, sheet].append((x, row.get(label[0]), row.get(label[1])))
    return groups


def summarize(values):
    """Require simultaneous signs across widths in the same utterance."""
    for mode in MODES:
        ids = {w: {i for i, row in enumerate(values[w]) if mode in row} for w in WIDTHS}
        common = set.intersection(*ids.values())
        for scope in ("available", "common"):
            for w in WIDTHS:
                group = ids[w] if scope == "available" else common
                clips = [values[w][i][mode] for i in sorted(group)]
                db = [v[0] for v in clips]
                pp = [v[1] for v in clips]
                required = WIDTHS if scope == "common" else (w,)
                paired = [values[w][i]["transition"][0]-values[w][i][mode][0] for i in group
                          if mode != "transition"
                          and all("transition" in values[v][i] for v in required)]
                yield dict(mode=mode, scope=scope, ms=w, clips=len(clips),
                           median_db=round(median(db), 6) if db else None,
                           median_pp=round(median(pp), 6) if pp else None,
                           db_down=sum(v < -1e-12 for v in db), pp_down=sum(v < -1e-12 for v in pp),
                           paired=len(paired), transition_lower=sum(v < -1e-12 for v in paired),
                           delta_db=round(median(paired), 6) if paired else None)


def consistent(values):
    for mode in MODES:
        matched = [tuple(row[mode] for row in clip)
                   for clip in zip(*(values[w] for w in WIDTHS), strict=True)
                   if all(mode in row for row in clip)]
        yield dict(mode=mode, clips=len(matched),
                   db_down_all=sum(all(db < -1e-12 for db, _ in clip) for clip in matched),
                   both_down_all=sum(all(max(db, pp) < -1e-12 for db, pp in clip)
                                     for clip in matched))


def analyze(groups, coverage_only):
    coverage, metrics, signs = [], [], []
    for (panel, transition, sheet), rows in groups.items():
        key = dict(panel=panel, transition=transition, sheet=sheet)
        values = {}
        for width in WIDTHS:
            plans = [pairs(len(x), a, b, width) for x, a, b in rows]
            coverage.append(dict(**key, ms=width, clips=len(rows),
                                 source=sum(a is not None for _, a, _ in rows),
                                 target=sum(b is not None for _, _, b in rows),
                                 both=sum(bool(a and b) for _, a, b in rows),
                                 overlap=sum(bool(a and b and a[1] > b[0]) for _, a, b in rows),
                                 **{m+"_pairs": sum(m in p for p in plans) for m in MODES}))
            if not coverage_only:
                values[width] = [measure(x, p) for (x, _, _), p in zip(rows, plans, strict=True)]
        if not coverage_only:
            metrics.extend({**key, **r} for r in summarize(values))
            signs.extend({**key, **r} for r in consistent(values))
    return coverage, metrics, signs


def run(folder, output, coverage_only=False):
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    tables = analyze(panels(folder), coverage_only)
    output.mkdir(mode=0o700)
    for name, rows in zip(("coverage", "metrics", "signs"), tables, strict=True):
        if rows:
            write_csv(output/(name+".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--coverage-only", action="store_true")
    run(**vars(parser.parse_args()))
