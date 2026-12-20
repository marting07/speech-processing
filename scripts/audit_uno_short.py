"""4.4.6: compare /u/ short windows on two frozen development panels."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_vowel_e import development, verify_freeze
from scripts.prepare_vowels_437 import digest
from scripts.validate_uno_b import write_csv
from signal_lab.uno_short import METRICS, WIDTHS, measure, windows

COUNTS = "d75f5c2c946f4997c0db6bf4c77bbff120a4b433ed80d73cd34549729c4d42e3"


def load(root):
    frozen = verify_freeze(root)
    if digest(root/"private_vowels_445/final/counts.csv") != COUNTS:
        raise ValueError("Changed 4.4.5 counts")
    cases = []
    for case, expected in zip(development(root), frozen, strict=True):
        panel, index, word, x, ref, a, b, _ = case
        if (panel, str(index)) != (expected["panel"], expected["index"]):
            raise ValueError("Changed development order")
        if word == "uno":
            cases.append((panel, index, x, ref, a, b))
    if Counter(c[0] for c in cases) != {"uno": 30, "five": 12}:
        raise ValueError("Unexpected /u/ cohorts")
    return cases


def plan(cases):
    groups = defaultdict(list)
    for panel, index, x, ref, a, b in cases:
        for sheet, bounds in (("agreement", ref), ("reader_a", a), ("reader_b", b)):
            post = None
            if bounds:
                post = max(a[1], b[1]) if sheet == "agreement" else bounds[1]
            for width in WIDTHS:
                slices = windows(len(x), bounds, post, width)
                groups[panel, sheet, width].append((index, x, bounds, slices))
    return groups


def coverage(groups):
    for (panel, sheet, width), cases in groups.items():
        yield dict(panel=panel, sheet=sheet, ms=width, clips=len(cases),
                   marked=sum(ref is not None for _, _, ref, _ in cases),
                   pairs=sum(bool(s) for _, _, _, s in cases),
                   triples=sum(len(s) == 3 for _, _, _, s in cases))


def comparisons(groups):
    # Keys include panel, reader, metric and support type: never pool their clips.
    values = defaultdict(dict)
    for (panel, sheet, width), cases in groups.items():
        for index, x, _, slices in cases:
            result = measure(x, slices)
            for metric in METRICS:
                pair = result.get("pair", {}).get(metric)
                control = result.get("control", {}).get(metric)
                for mode in ("pair", "triple"):
                    group = values[panel, sheet, mode, metric, width]
                    if pair is not None and (mode == "pair" or control is not None):
                        group[index] = (pair, control if mode == "triple" else None)
    return values


def summarize(values):
    for (panel, sheet, mode, metric, width), group in values.items():
        common = set.intersection(*(set(values[panel, sheet, mode, metric, w]) for w in WIDTHS))
        for scope, ids in (("available", sorted(group)), ("common", sorted(common))):
            pairs = [group[i][0] for i in ids]
            controls = [group[i][1] for i in ids] if mode == "triple" else []
            delta = [p-c for p, c in zip(pairs, controls)] if controls else pairs
            yield dict(panel=panel, sheet=sheet, mode=mode, metric=metric, ms=width,
                       scope=scope, clips=len(ids),
                       boundary=round(median(pairs), 6) if pairs else None,
                       interior=round(median(controls), 6) if controls else None,
                       contrast=round(median(delta), 6) if delta else None,
                       negative=sum(v < -1e-12 for v in delta),
                       equal=sum(abs(v) <= 1e-12 for v in delta),
                       positive=sum(v > 1e-12 for v in delta))


def run(root, output, coverage_only=False):
    if output.exists():
        raise FileExistsError("Choose a fresh private directory")
    groups = plan(load(root))
    output.mkdir(mode=0o700)
    write_csv(output/"coverage.csv", list(coverage(groups)))
    if not coverage_only:
        write_csv(output/"metrics.csv", list(summarize(comparisons(groups))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--coverage-only", action="store_true")
    run(ROOT/"trained_models", **vars(parser.parse_args()))
