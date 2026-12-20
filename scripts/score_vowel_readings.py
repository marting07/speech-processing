"""Score frozen spectral readings on original development clips. Aggregates only."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.vowel_agreement import consensus, review
from scripts.vowel_plates import WORDS, cohort, fingerprint
from signal_lab.vowel_space import FS, METHODS, estimate, nucleus, token


def measure(cases, a, b):
    for key, word, x in cases:
        left, right = a[key], b[key]
        vowel, region = WORDS[word]
        ref = consensus(left, right)
        center = None
        points = {m: None for m in METHODS}
        if ref:
            bounds = (ref.start * FS // 1000, ref.end * FS // 1000)
            auto = nucleus(x, region)
            if auto is not None:
                center = bounds[0] <= sum(auto) / 2 < bounds[1]
            points = {m: token(frames) for m, frames in estimate(x, bounds).items()}
        yield vowel, left, right, ref, center, points


def median(values):
    return round(float(np.median(values)), 2) if values else ""


def summarize(records):
    for vowel in ("all", *"aeiou"):
        group = [r for r in records if vowel == "all" or r[0] == vowel]
        if not group:
            continue
        both = [(a, b) for _, a, b, *_ in group if a and b]
        agreed = [r for r in group if r[3]]
        counts = dict(vowel=vowel, total=len(group), both_marked=len(both),
                      start_gap_ms=median([abs(a.start-b.start) for a, b in both]),
                      end_gap_ms=median([abs(a.end-b.end) for a, b in both]),
                      nuclei=len(agreed), auto_found=sum(r[4] is not None for r in agreed),
                      center_inside=sum(r[4] is True for r in agreed),
                      triplets=sum(all(r[3].hz) for r in agreed))
        for i in range(3):
            gaps = [abs(a.hz[i]-b.hz[i]) for _, a, b, *_ in agreed
                    if a.hz[i] and b.hz[i]]
            refs = [(r[3].hz[i], r[5]) for r in agreed if r[3].hz[i]]
            for sample, methods in (("available", METHODS), ("common", METHODS),
                                    ("fh", METHODS[:2])):
                for method in methods:
                    required = (method,) if sample == "available" else methods
                    errors = [points[method][i]-target for target, points in refs
                              if all(points[m] is not None for m in required)]
                    absolute = [abs(e) for e in errors]
                    yield dict(**counts, formant=f"F{i+1}", both_hz=len(gaps),
                               reader_gap_hz=median(gaps), references=len(refs),
                               sample=sample, method=method, measured=len(errors),
                               mae_hz=round(float(np.mean(absolute)), 2) if errors else "",
                               medae_hz=median(absolute), median_bias_hz=median(errors),
                               within_100=sum(e <= 100 for e in absolute))


def score(first, second, lock):
    cases = list(cohort())
    a, b, current = review(first, second, fingerprint(cases), {r[0] for r in cases})
    if current != json.loads(lock.read_text()):
        raise ValueError("Cohort, annotation or protocol changed after freeze")
    return list(summarize(list(measure(cases, a, b))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "lock"):
        parser.add_argument(name, type=Path)
    rows = score(**vars(parser.parse_args()))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
