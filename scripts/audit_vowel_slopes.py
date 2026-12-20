"""4.4.4: compare acoustic slopes of E rises with equal observable histories."""
import argparse
import csv
from pathlib import Path
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_vowel_e import development, verify_freeze
from scripts.audit_vowel_geometry import SHEETS, label
from scripts.prepare_vowels_437 import digest
from scripts.validate_uno_b import write_csv
from signal_lab.adaptive_vowels import locate
from signal_lab.vowel_e_trace import trace
from signal_lab.vowel_slopes import TERMS, decompose

LOCKS = {
    "paths.csv": "f65efa6536e4796bc228f98e87d42988dccca7e8152dc70b8be236910a69cb56",
    "records.csv": "d59eeaea86fa6584647b26cb59adedc16fad5c60f8536b27f3ef59bbe96955db",
}


def verify_rows(folder, name, rows):
    path = folder/name
    if digest(path) != LOCKS[name]:
        raise ValueError("Changed 4.4.3 closure")
    with path.open(newline="") as stream:
        for old, new in zip(csv.DictReader(stream), rows, strict=True):
            if any(("" if new.get(k) is None else str(new[k])) != v for k, v in old.items()):
                raise ValueError("Different 4.4.3 trajectory or label")


def replay(root):
    frozen = verify_freeze(root)
    records, paths, steps, rises = [], [], [], []
    for case, expected in zip(development(root), frozen, strict=True):
        panel, index, _, x, consensus, a, b, _ = case
        decisions = locate(x)
        if (expected["panel"] != panel or expected["index"] != str(index)
                or any(expected[m] != (str(c.center) if c else "") for m, c in decisions.items())):
            raise ValueError("Changed panel order or frozen center")
        e = decisions["E"]
        grid, _ = trace(x, e)
        stats, path, deltas, rise = decompose(grid)
        if stats.get("winner_ms") != (e.center if e else None):
            raise ValueError("Changed E maximum")
        key = dict(panel=panel, index=index)
        paths.extend({**key, **p} for p in path)
        steps.extend(dict(**key, end_ms=t, **v) for t, v in deltas.items())
        for sheet, ref in zip(SHEETS, (consensus, a, b), strict=True):
            outcome = label(e, stats, ref)
            records.append(dict(**key, sheet=sheet, scores=len(path), **stats, **outcome))
            if rise and outcome["result"] in ("hit", "late"):
                rises.append(dict(**key, sheet=sheet, result=outcome["result"], **rise))
    folder = root/"private_vowels_443/final"
    verify_rows(folder, "paths.csv", paths)
    verify_rows(folder, "records.csv", records)
    return steps, rises


def compare(rows, mode):
    """Standardize to the distribution of late clips, not the number of windows."""
    groups = {}
    for row in rows:
        length = row["length"] if mode == "exact" else 1
        group = groups.setdefault(length, {"hit": [], "late": []})
        group[row["result"]].append(row[mode])
    strata = []
    for length, group in sorted(groups.items()):
        hits, late = group["hit"], group["late"]
        out = dict(steps=length, hits=len(hits), late=len(late))
        for k in TERMS:
            h = [r[k] for r in hits]
            l = [r[k] for r in late]
            out["hit_"+k] = fmean(h) if h else None
            out["late_"+k] = fmean(l) if l else None
            out["within_"+k] = sum(min(h) <= v <= max(h) for v in l) if h and l else None
        strata.append(out)
    paired = [s for s in strata if s["hits"] and s["late"]]
    n = sum(s["late"] for s in paired)
    result = dict(hits=sum(r["result"] == "hit" for r in rows),
                  late=sum(r["result"] == "late" for r in rows),
                  matched_hits=sum(s["hits"] for s in paired), matched_late=n)
    for k in TERMS:
        for group in ("hit_", "late_"):
            result[group+k] = (sum(s["late"]*s[group+k] for s in paired)/n if n else None)
        result["delta_"+k] = result["late_"+k]-result["hit_"+k] if n else None
        result["within_"+k] = sum(s["within_"+k] for s in paired) if n else None
    return strata, result


def tables(rises):
    strata, summary = [], []
    for panel in ("uno", "five"):
        for sheet in SHEETS:
            rows = [r for r in rises if r["panel"] == panel and r["sheet"] == sheet]
            for mode in ("exact", "last"):
                key = dict(panel=panel, sheet=sheet, mode=mode)
                groups, result = compare(rows, mode)
                strata.extend({**key, **s} for s in groups)
                summary.append({**key, **result})
    for row in strata+summary:
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 6) or 0.
    return strata, summary


def run(root, output):
    if output.exists():
        raise FileExistsError("Choose a new private output directory")
    steps, rises = replay(root)
    strata, summary = tables(rises)
    output.mkdir(mode=0o700)
    write_csv(output/"steps.csv", steps)
    write_csv(output/"strata.csv", strata)
    write_csv(output/"summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(ROOT/"trained_models", parser.parse_args().output)
