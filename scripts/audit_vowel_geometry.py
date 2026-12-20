"""4.4.3: compare frozen E trajectories on the two development panels."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_vowel_disjoint import PREVIOUS
from scripts.audit_vowel_e import coverage, development, verify_freeze
from scripts.prepare_vowels_437 import digest
from scripts.validate_uno_b import write_csv
from signal_lab.adaptive_vowels import locate
from signal_lab.vowel_e_trace import trace
from signal_lab.vowel_geometry import geometry

SHEETS = ("consensus", "reader_a", "reader_b")


def measure(x, expected):
    decisions = locate(x)
    if any(expected[m] != (str(c.center) if c else "") for m, c in decisions.items()):
        raise ValueError("Changed 4.4 center")
    e = decisions["E"]
    grid, _ = trace(x, e)
    stats, path = geometry({c: r["factors"]["E"][-1] for c, r in grid.items()})
    if stats.get("winner_ms") != (e.center if e else None):
        raise ValueError("Wrong E maximum")
    return e, stats, path


def label(e, stats, bounds):
    outcome = coverage(e, bounds)
    row = dict(coverage=outcome or "no_ref", result=outcome or "no_ref", previous_hit=None)
    if bounds is not None and e is not None:
        if outcome != "hit":
            row["result"] = "early" if e.center < bounds[0] else "late"
        prior = stats["previous_ms"]
        if prior is not None:
            row["previous_hit"] = bounds[0] <= prior < bounds[1]
    return row


def evaluate(cases, frozen):
    records, paths = [], []
    for case, expected in zip(cases, frozen, strict=True):
        panel, index, _, x, consensus, a, b, _ = case
        if expected["panel"] != panel or expected["index"] != str(index):
            raise ValueError("Changed panel order")
        e, stats, path = measure(x, expected)
        key = dict(panel=panel, index=index)
        paths.extend({**key, **point} for point in path)
        for sheet, ref in zip(SHEETS, (consensus, a, b), strict=True):
            records.append(dict(**key, sheet=sheet, scores=len(path),
                                **stats, **label(e, stats, ref)))
    return records, paths


def check_coverage(root, records):
    path = root/"private_vowels_441/final/coverage.csv"
    if digest(path) != PREVIOUS["coverage.csv"]:
        raise ValueError("Changed 4.4.1 coverage")
    with path.open(newline="") as stream:
        for previous in csv.DictReader(stream):
            rows = [r for r in records if r["panel"] == previous["panel"]
                    and r["sheet"] == "consensus"]
            counts = Counter(r["coverage"] for r in rows)
            counts.update(clips=len(rows), scores=sum(r["scores"] for r in rows))
            if any(counts[k] != int(v) for k, v in previous.items() if k != "panel"):
                raise ValueError("Coverage differs from 4.4.1")


def summarize(records):
    for panel in ("uno", "five"):
        for sheet in SHEETS:
            rows = [r for r in records if r["sheet"] == sheet and r["panel"] == panel]
            counts = Counter(r["result"] for r in rows)
            for group in ("hit", "miss", "early", "late", "disjoint"):
                if group == "miss":
                    subset = [r for r in rows if r["result"] in ("early", "late")]
                elif group == "disjoint":
                    subset = [r for r in rows if r["coverage"] == "disjoint"]
                else:
                    subset = [r for r in rows if r["result"] == group]
                shapes = Counter(r["shape"] for r in subset)
                out = dict(panel=panel, sheet=sheet, group=group, clips=len(rows),
                           no_ref=counts["no_ref"], missing=counts["missing"], n=len(subset),
                           start=shapes["start"], rise=shapes["rise"], valley=shapes["valley"],
                           prior_hit=sum(r["previous_hit"] is True for r in subset),
                           prior_edge=sum(r["previous_edge"] is True for r in subset),
                           multi_run=sum(r["runs"] > 1 for r in subset),
                           winner_edge=sum(r["winner_edge"] for r in subset),
                           peaks=sum(r["peaks"] for r in subset),
                           edge_peaks=sum(r["edge_peaks"] for r in subset),
                           valleys=sum(r["valleys"] for r in subset))
                for field in ("entry_db", "exit_db", "separation_ms", "margin_db", "depth_db"):
                    values = [r[field] for r in subset if r[field] is not None]
                    out[field+"_n"] = len(values)
                    out[field] = round(median(values), 5) if values else None
                yield out


def sensitivity(records):
    """Post hoc checks only. Never choose another center or learn a cutoff."""
    for panel in ("uno", "five"):
        for sheet in SHEETS:
            pairs = [r for r in records if r["sheet"] == sheet and r["panel"] == panel
                     and r["result"] in ("hit", "early", "late")]
            out = dict(panel=panel, sheet=sheet)
            for field in ("entry_db", "exit_db"):
                hits = [r[field] for r in pairs if r["result"] == "hit" and r[field] is not None]
                misses = [r[field] for r in pairs if r["result"] != "hit" and r[field] is not None]
                out[field+"_miss_n"] = len(misses)
                out[field+"_within_hit_range"] = (sum(min(hits) <= v <= max(hits) for v in misses)
                                                   if hits else None)
            prior = [r for r in pairs if r["previous_hit"] is not None]
            for key, group in (("all", prior),
                               ("prior_internal", [r for r in prior if not r["previous_edge"]]),
                               ("both_internal", [r for r in prior if not r["previous_edge"]
                                                  and not r["winner_edge"]])):
                out[key+"_n"] = len(group)
                out[key+"_gains"] = sum(r["result"] != "hit" and r["previous_hit"] for r in group)
                out[key+"_losses"] = sum(r["result"] == "hit" and not r["previous_hit"] for r in group)
            yield out


def run(root, output):
    if output.exists():
        raise FileExistsError("Choose a new private output directory")
    frozen = verify_freeze(root)
    records, paths = evaluate(development(root), frozen)
    check_coverage(root, records)
    output.mkdir(mode=0o700)
    fields = list(dict.fromkeys(k for row in records for k in row))
    write_csv(output/"records.csv", [{k: row.get(k) for k in fields} for row in records])
    write_csv(output/"paths.csv", paths)
    write_csv(output/"summary.csv", list(summarize(records)))
    write_csv(output/"sensitivity.csv", list(sensitivity(records)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(ROOT/"trained_models", parser.parse_args().output)
