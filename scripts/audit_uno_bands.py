"""4.4.7: report all spectral bands, without selecting or changing E."""
import argparse
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_vowel_e import UNO_LOCK, digest, verify_freeze
from scripts.validate_uno_b import inputs, verified, write_csv
from signal_lab.uno_bands import WIDTHS, measure, regions

PROFILE = "e3bb6fd2c889fe48a17eaeac4354f6ad7c83ac982a17ee85f513bd76f264905f"
METRICS = "d40be7a516164e8fb8b3842df284f8e537b07a952c520760070aff2b5b2010a0"


def load(root):
    verify_freeze(root)
    folder = root/"private_uno_434/secondary"
    if (digest(folder/"lock.json") != UNO_LOCK or digest(ROOT/"signal_lab/uno_short.py") != PROFILE
            or digest(root/"private_vowels_446/run/metrics.csv") != METRICS):
        raise ValueError("Changed /uno/ annotations or 4.4.6 closure")
    cases, _, _ = inputs(root/"private_vowels_431")
    refs = verified(folder, cases)
    return [(x, shared, a, b) for (_, x), shared, a, b in
            zip(cases, refs["zoom"], refs["zoom_a"], refs["zoom_b"], strict=True)]


def plan(cases):
    groups = {}
    for index, (x, shared, a, b) in enumerate(cases):
        for sheet, marks in (("agreement", shared), ("reader_a", a), ("reader_b", b)):
            u, n = marks.get("u"), marks.get("n")
            for w in WIDTHS:
                parts = regions(len(x), u, n, w)
                gap = overlap = None
                if parts:
                    gap = n[0]-u[1]
                    post = max(a["u"][1], b["u"][1]) if sheet == "agreement" else u[1]
                    overlap = max(0, min(post+w, n[1])-max(post, n[0]))
                groups.setdefault((sheet, w), []).append(
                    (index, x, bool(u and n), parts, gap, overlap))
    return groups


def coverage(groups):
    for (sheet, width), rows in groups.items():
        gaps = [gap for _, _, _, parts, gap, _ in rows if parts]
        overlaps = [overlap for _, _, _, parts, _, overlap in rows if parts]
        yield dict(sheet=sheet, ms=width, clips=len(rows), both=sum(r[2] for r in rows),
                   pairs=len(gaps), median_gap_ms=median(gaps) if gaps else None,
                   gap_windows=sum("G" in r[3] for r in rows),
                   controls=sum("A" in r[3] for r in rows),
                   post446_none=overlaps.count(0), post446_full=overlaps.count(width),
                   post446_partial=sum(0 < v < width for v in overlaps))


def band_rows(items):
    """Aggregate per-clip differences, never differences of panel medians."""
    for i in range(16):
        pp = [float(r["pp"][i]) for r in items]
        db = [float(r["db"][i]) for r in items if np.isfinite(r["db"][i])]
        extra = [float(r["extra"][i]) for r in items if "extra" in r]
        yield dict(low_hz=250*i, high_hz=250*(i+1), clips=len(pp),
                   median_pp=round(median(pp), 6) if pp else None,
                   up=sum(v > 1e-12 for v in pp), down=sum(v < -1e-12 for v in pp),
                   tv_contribution=round(sum(map(abs, pp))/(200*len(pp)), 9) if pp else None,
                   db_clips=len(db), median_db=round(median(db), 6) if db else None,
                   db_up=sum(v > 1e-12 for v in db), db_down=sum(v < -1e-12 for v in db),
                   excess_abs_pp=round(median(extra), 6) if extra else None)


def summarize(measurements):
    for sheet in dict.fromkeys(s for s, _ in measurements):
        for comparison in ("UN", "UG", "GN", "control"):
            key = "AU" if comparison == "control" else comparison
            valid = {w: {i for i, r in measurements[sheet, w].items() if key in r}
                     for w in WIDTHS}
            common = set.intersection(*valid.values())
            for width, available in valid.items():
                for scope, ids in (("available", available), ("common", common)):
                    items = []
                    for index in sorted(ids):
                        values = measurements[sheet, width][index]
                        if comparison == "control":
                            extra = abs(values["UN"]["pp"])-abs(values["AU"]["pp"])
                            items.append(dict(**values["UN"], extra=extra))
                        else:
                            items.append(values[key])
                    for row in band_rows(items):
                        yield dict(sheet=sheet, comparison=comparison, ms=width, scope=scope, **row)


def pooled(measurements):
    """Exploratory within-clip consistency across all widths, not independent votes."""
    for sheet in dict.fromkeys(s for s, _ in measurements):
        for key in ("UN", "UG", "GN"):
            by_width = {w: {i: item[key] for i, item in measurements[sheet, w].items()
                            if key in item and item[key]["pooled_db"] is not None} for w in WIDTHS}
            ids = sorted(set.intersection(*(set(v) for v in by_width.values())))
            changes = [[by_width[w][i]["pooled_db"] for w in WIDTHS] for i in ids]
            shares = [[float(by_width[w][i]["pp"][2:4].sum()) for w in WIDTHS] for i in ids]
            for j, w in enumerate(WIDTHS):
                yield dict(sheet=sheet, comparison=key, ms=w, clips=len(ids),
                           median_db=round(median(v[j] for v in changes), 6) if ids else None,
                           median_pp=round(median(v[j] for v in shares), 6) if ids else None,
                           db_down=sum(v[j] < -1e-12 for v in changes),
                           pp_down=sum(v[j] < -1e-12 for v in shares),
                           db_down_all=sum(max(v) < -1e-12 for v in changes),
                           both_down_all=sum(max(a+b) < -1e-12
                                             for a, b in zip(changes, shares, strict=True)))


def run(root, output, coverage_only=False):
    if output.exists():
        raise FileExistsError("Choose a fresh private directory")
    groups = plan(load(root))
    output.mkdir(mode=0o700)
    write_csv(output/"coverage.csv", list(coverage(groups)))
    if not coverage_only:
        measurements = {key: {index: measure(x, parts) for index, x, _, parts, _, _ in rows}
                        for key, rows in groups.items()}
        write_csv(output/"bands.csv", list(summarize(measurements)))
        write_csv(output/"pooled.csv", list(pooled(measurements)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--coverage-only", action="store_true")
    run(ROOT/"trained_models", **vars(parser.parse_args()))
