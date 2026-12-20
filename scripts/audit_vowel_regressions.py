"""Audit the frozen pre-nucleus regressions in tres and vida (development only)."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_vowels_437 import METHODS, WORDS, digest, panel, write_csv
from scripts.score_vowels_437 import read_panel, readings
from signal_lab.vowel_regression import candidates, diagnose, transition

LOCK = "53ad3c89d0aedf58fad49531a06c487f41839e213ace257eaa667aa295050787"


def verified_data(folder, readers):
    sealed = read_panel(folder)
    if digest(readers/"lock.json") != LOCK:
        raise ValueError("Not the 4.3.8 closure")
    cases, signature = panel(ROOT/"mswc_microset/es")
    if signature != json.loads((folder/"freeze.json").read_text())["panel"]:
        raise ValueError("Different development data")
    traces = {}
    for code, word, x in cases:
        grid, decisions = candidates(x)
        centers = {m: decisions[m].center if decisions[m] else None for m in METHODS}
        if dict(vowel=WORDS[word], **centers) != sealed[code]:
            raise ValueError("Changed frozen decision")
        if word in ("tres", "vida"):
            traces[code] = (word, x, grid, decisions)
    lock, marks = readings(readers, sealed)
    if lock != json.loads((readers/"lock.json").read_text()):
        raise ValueError("Changed annotations")
    return traces, marks


def details(traces, marks):
    rows = []
    for code, (word, x, grid, decisions) in traces.items():
        reference = marks["consensus"][code]
        if reference is None:
            continue
        readers = [marks[k][code] for k in ("reader_a", "reader_b")]
        profile = transition(x, reference)
        for method in ("B2", "B3"):
            result = diagnose(grid, decisions["B"], decisions[method], method, reference, readers)
            rows.append(dict(case=code, word=word, method=method, **profile, **result))
    losses = []
    for method in ("B2", "B3"):
        group = [r for r in rows if r["method"] == method]
        lost = [r for r in group if r["category"] == "lost"]
        losses.append({r["case"] for r in lost})
        if (Counter((r["word"], r["category"]) for r in group) !=
                {("tres", "lost"): 2, ("tres", "retained"): 8, ("vida", "lost"): 2,
                 ("vida", "retained"): 7, ("vida", "gained"): 1}
                or any(r["offset_start_ms"] >= 0 for r in lost)):
            raise ValueError("Not the 4.3.8 outcomes")
    if losses[0] != losses[1]:
        raise ValueError("Unexpected regression membership")
    return rows


def summary(rows):
    for method in ("B2", "B3"):
        for word in ("both", "tres", "vida"):
            for category in ("lost", "retained"):
                group = [r for r in rows if r["method"] == method and r["category"] == category
                         and word in ("both", r["word"])]
                advanced = [r for r in group if r["shift_ms"] < 0]
                out = dict(method=method, word=word, category=category, n=len(group),
                           advanced=len(advanced),
                           less_stable_advanced=sum(r["chosen_change"] > r["base_change"]
                                                    for r in advanced),
                           lower_p_advanced=sum(r["chosen_p"] < r["base_p"] for r in advanced),
                           onset_pairs=sum(r["onset_change"] is not None for r in group),
                           inner_pairs=sum(r["inner_change"] is not None for r in group),
                           outside_both=sum(r["outside_both"] for r in group),
                           priority_tips=sum(r["priority_tips_pair"] for r in group)
                           if category == "lost" else "",
                           interior_tips=sum(r["priority_tips_interior"] for r in group)
                           if category == "lost" else "",
                           energy_tips=sum(r["energy_tips_pair"] for r in group)
                           if category == "lost" else "",
                           same_rival=sum(r["inside_is_b"] for r in group)
                           if category == "lost" else "")
                for field in ("duration_ms", "shift_ms", "offset_start_ms", "pre_ms", "overlap_ms",
                              "eligible_inside", "pre_p", "inner_p", "onset_change", "inner_change",
                              "base_p", "chosen_p", "base_change", "chosen_change",
                              "before_energy_db", "before_periodicity_db", "before_priority_db",
                              "before_total_db", "after_energy_db", "after_periodicity_db",
                              "after_priority_db", "after_total_db", "interior_energy_db",
                              "interior_periodicity_db", "interior_priority_db", "interior_total_db"):
                    values = [r[field] for r in group if r.get(field) is not None]
                    out[field] = round(median(values), 5) if values else ""
                yield out


def run(folder, readers, output):
    if output.exists():
        raise FileExistsError("Choose a new private output directory")
    rows = details(*verified_data(folder, readers))
    output.mkdir(mode=0o700)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(output/"details.csv", [{k: r.get(k) for k in fields} for r in rows])
    write_csv(output/"summary.csv", list(summary(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "readers", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
