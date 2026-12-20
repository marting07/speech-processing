"""4.4: compare audio-only decisions on two separately sealed development panels."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_uno_b_errors import LOCK as UNO_LOCK
from scripts.audit_vowel_regressions import LOCK as FIVE_LOCK
from scripts.benchmark_uno_adaptive import contains, mid, overlap
from scripts.prepare_vowels_437 import WORDS, digest, panel
from scripts.score_vowels_437 import read_panel, readings
from scripts.validate_uno_b import inputs, verified, verify_code, write_csv
from signal_lab.adaptive_vowels import BASES, METHODS, locate

UNO_DETAIL = "7534b6945a03ac173b1a61897db0e0e79da62d8a497726e21c763fe5d49ae2fd"


def checked(x, expected):
    decisions = locate(x)
    for m in BASES:
        c = decisions[m]
        if (c.center if c else None) != expected[m]:
            raise ValueError("Frozen center changed")
    return decisions


def uno(root):
    verify_code()
    readers = root/"private_uno_434/secondary"
    detail = root/"private_uno_436/run/detail.csv"
    if digest(readers/"lock.json") != UNO_LOCK or digest(detail) != UNO_DETAIL:
        raise ValueError("Changed uno closure")
    cases, _, _ = inputs(root/"private_vowels_431")
    with detail.open(newline="") as stream:
        previous = list(csv.DictReader(stream))
    decisions = []
    for i, ((_, x), row) in enumerate(zip(cases, previous, strict=True), 1):
        if row["case"] != f"U{i:02}":
            raise ValueError("Changed uno ordering")
        expected = {m: int(row[m+"_ms"]) if row[m+"_ms"] else None for m in BASES}
        decisions.append(checked(x, expected))
    refs = verified(readers, cases)
    return [("u", d, r.get("u"), a.get("u"), b.get("u"))
            for d, r, a, b in zip(decisions, refs["zoom"], refs["zoom_a"],
                                  refs["zoom_b"], strict=True)]


def five(root):
    folder = root/"private_vowels_437"
    readers = folder/"readers"
    if digest(readers/"lock.json") != FIVE_LOCK:
        raise ValueError("Changed five-vowel closure")
    frozen = read_panel(folder/"panel")
    cases, signature = panel(ROOT/"mswc_microset/es")
    if signature != json.loads((folder/"panel/freeze.json").read_text())["panel"]:
        raise ValueError("Changed development panel")
    predictions = {k: checked(x, frozen[k]) for k, _, x in cases}
    lock, refs = readings(readers, frozen)
    if lock != json.loads((readers/"lock.json").read_text()):
        raise ValueError("Changed five-vowel annotations")
    return [(WORDS[w], predictions[k], refs["consensus"][k],
             refs["reader_a"][k], refs["reader_b"][k]) for k, w, _ in cases]


def summarize(cohort, cases):
    for index, sheet in enumerate(("consensus", "reader_a", "reader_b"), 2):
        for vowel in (("all", *"aeiou") if cohort == "five" else ("all",)):
            group = [r for r in cases if vowel == "all" or r[0] == vowel]
            pairs = [(r[1], r[index]) for r in group if r[index] is not None]
            for m in METHODS:
                errors, ious = [], []
                hits = gained = lost = early = late = missing = 0
                for decisions, ref in pairs:
                    base, c = decisions["B"], decisions[m]
                    old, new = contains(base, ref), contains(c, ref)
                    hits += int(new)
                    gained += int(new and not old)
                    lost += int(old and not new)
                    if c is None:
                        missing += 1
                        continue
                    early += int(c.center < ref[0])
                    late += int(c.center >= ref[1])
                    if base is not None:
                        errors.append(abs(c.center-sum(ref)/2))
                        ious.append(overlap(c, ref))
                yield dict(panel=cohort, sheet=sheet, vowel=vowel, method=m,
                           clips=len(group), windows=sum(r[1][m] is not None for r in group),
                           refs=len(pairs), hits=hits, gained=gained, lost=lost, early=early,
                           late=late, missing=missing, paired=len(errors),
                           median_abs_ms=mid(errors), median_iou=mid(ious))


def objectives(cases):
    targets = {"uno_u": [], "five_u": [], "five_ei": []}
    for panel_name, records in cases.items():
        for vowel, decisions, ref, _, _ in records:
            if ref is None:
                continue
            correct = {m for m, c in decisions.items() if contains(c, ref)}
            if vowel == "u" and "B" not in correct and {"B2", "B3"} <= correct:
                targets[panel_name+"_u"].append(correct)
            if vowel in ("e", "i") and "B" in correct and not {"B2", "B3"} & correct:
                targets["five_ei"].append(correct)
    sizes = {k: len(v) for k, v in targets.items()}
    if sizes != {"uno_u": 4, "five_u": 2, "five_ei": 4}:
        raise ValueError("Unexpected frozen gains or regressions")
    return {m: {k: sum(m in hit for hit in subset) for k, subset in targets.items()}
            for m in METHODS}


def run(root, output):
    if output.exists():
        raise FileExistsError("Use a new output directory")
    cases = {"uno": uno(root), "five": five(root)}
    rows = [row for name, records in cases.items() for row in summarize(name, records)]
    goals = objectives(cases)
    totals = []
    for m in METHODS:
        by_panel = {r["panel"]: r for r in rows if r["method"] == m
                    and r["sheet"] == "consensus" and r["vowel"] == "all"}
        rates = [r["hits"]/r["refs"] for r in rows if r["panel"] == "five"
                 and r["sheet"] == "consensus" and r["vowel"] != "all" and r["method"] == m]
        passed = not any(r["lost"] for r in by_panel.values()) and sum(goals[m].values()) == 10
        totals.append(dict(method=m, **goals[m], five_macro_pct=round(100*mean(rates), 2)
                           if len(rates) == 5 else "", meets_all=passed))
    output.mkdir(mode=0o700)
    write_csv(output/"metrics.csv", rows)
    write_csv(output/"objectives.csv", totals)
    write_csv(output/"centers.csv", [dict(panel=name, index=i, **{
        m: c.center if c else None for m, c in row[1].items()})
        for name, records in cases.items() for i, row in enumerate(records, 1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(ROOT/"trained_models", parser.parse_args().output)
