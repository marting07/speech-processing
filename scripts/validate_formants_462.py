"""Paired 4.6.2 validation. No annotations enter any estimator."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_formant_validation import WORDS, panel, readers, verify, write_csv
from scripts.vowel_agreement import consensus
from signal_lab import formant_adaptive, formant_strategies, formant_tracking
from signal_lab.formant_assignment import contained
from signal_lab.vowel_space import token

METHODS = ("4.5", "A", "E", "F")
VOWELS = tuple("aeiou")
SHEETS = ("consensus", "reader_a", "reader_b")


def infer(samples):
    base = formant_tracking.track(samples)
    prior = formant_adaptive.track(samples)
    new = formant_strategies.track(samples)
    series = {"4.5": base.smoothed, "A": prior.variants["A"].smoothed,
              "E": new.variants["E"].smoothed, "F": new.variants["F"].smoothed}
    if not all(np.array_equal(base.times, v.times) for v in (prior, new)):
        raise ValueError("Nonidentical time grids")
    expected = np.isfinite(base.measured)
    if any(not np.array_equal(np.isfinite(y), expected) for y in series.values()):
        raise ValueError("Unpaired trajectories")
    return base.times, series


def trajectory(y):
    valid = np.isfinite(y).all(axis=1)
    adjacent = valid[1:] & valid[:-1]
    jumps = adjacent & (abs(np.diff(y, axis=0)) > 350).any(axis=1)
    return dict(frames=len(y), detected=int(valid.sum()), adjacent=int(adjacent.sum()),
                jumps=int(jumps.sum()))


def errors(times, series, ref):
    if ref is None:
        return None
    inside = contained(times, ref)
    targets = np.array(ref.hz, dtype=float)
    result = {}
    for name, values in series.items():
        hz = token(values[inside])
        result[name] = None if hz is None else abs(hz-targets)
    return targets, result


def summarize(readings):
    """Separate missing references from missing estimates. Keep clips paired."""
    agreement, metrics, joint = [], [], []
    for label, dataset in readings.items():
        sheet, vowel = label
        rows = [r for r in dataset if r is not None]
        common = [y for target, y in rows if np.isfinite(target[1:]).all()]
        keys = dict(sheet=sheet, vowel=vowel)
        agreement.append(dict(**keys, clips=len(dataset), intervals=len(rows),
                              **{f"f{k+1}": sum(int(np.isfinite(t[k])) for t, _ in rows)
                                 for k in range(3)}, f2_f3=len(common)))
        def hits(m):
            return np.array([y[m] is not None and (y[m][1:] <= 100).all()
                             for y in common], dtype=bool)
        baseline = hits("4.5")
        for m in METHODS:
            for k in range(3):
                eligible = [y[m] for target, y in rows if np.isfinite(target[k])]
                err = [v[k] for v in eligible if v is not None]
                metrics.append(dict(**keys, method=m, formant=k+1, references=len(eligible),
                                    measured=len(err), within100=sum(int(e <= 100) for e in err),
                                    mae_hz=round(float(np.mean(err)), 3) if err else None,
                                    median_hz=round(float(np.median(err)), 3) if err else None))
            found = hits(m)
            joint.append(dict(**keys, method=m, references=len(common),
                              measured=sum(y[m] is not None for y in common), hits=int(found.sum()),
                              percent=round(100*float(found.mean()), 3) if len(common) else None,
                              gains=int((found & ~baseline).sum()), losses=int((baseline & ~found).sum())))
    macro = []
    for sheet in SHEETS:
        for m in METHODS:
            values = [r["hits"]/r["references"] for r in joint if r["sheet"] == sheet
                      and r["method"] == m and r["vowel"] in VOWELS and r["references"]]
            macro.append(dict(sheet=sheet, method=m, vowels=len(values),
                              percent=round(100*float(np.mean(values)), 3) if len(values) == 5 else None))
    return dict(coverage=agreement, metrics=metrics, joint=joint, macro=macro)


def evaluate(cases, a, b):
    readings, tracks = defaultdict(list), defaultdict(list)
    for code, word, samples in cases:
        times, series = infer(samples)
        for m, y in series.items():
            summary = trajectory(y)
            for vowel in ("all", WORDS[word]):
                tracks[vowel, m].append(summary)
        refs = (consensus(a[code], b[code]), a[code], b[code])
        for sheet, ref in zip(SHEETS, refs, strict=True):
            result = errors(times, series, ref)
            for vowel in ("all", WORDS[word]):
                readings[sheet, vowel].append(result)
    totals = [dict(vowel=vowel, method=m, clips=len(batch),
                   **{k: sum(r[k] for r in batch) for k in batch[0]})
              for (vowel, m), batch in tracks.items()]
    return dict(trajectories=totals, **summarize(readings))


def locked(folder):
    a, b, actual = readers(folder)
    if json.loads((folder/"readings.json").read_text()) != actual:
        raise ValueError("Readings changed since sealing")
    return a, b


def run(folder, output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    a, b = locked(folder)
    cases, signature = panel()
    if json.loads((folder/"freeze.json").read_text())["panel"] != signature:
        raise ValueError("Panel mismatch")
    tables = evaluate(cases, a, b)
    verify()
    if locked(folder) != (a, b):
        raise ValueError("Inputs changed during evaluation")
    output.mkdir(mode=0o700)
    for name, rows in tables.items():
        write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
