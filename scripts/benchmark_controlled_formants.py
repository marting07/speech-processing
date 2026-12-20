"""Stage 4.7: audio-only inference followed by paired synthetic scoring."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_formant_validation import digest, verify as verify_prior, write_csv
from scripts.validate_formants_462 import METHODS, infer
from signal_lab.controlled_speech import FS, LENGTH, ONSET, STEADY, stimuli
from signal_lab.vowel_space import FRAME, HOP

MANIFEST = "738ff2e0fc2841a584c29cb37da02cf020b9080d3579e7dc8ebd69ca7246a276"


def verify():
    verify_prior()
    manifest = ROOT/"docs/formant_validation_462.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.6.2 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen input: {name}")


def masks(times):
    starts = np.arange(0, LENGTH-FRAME+1, HOP)
    if not np.array_equal(times, (starts+(FRAME-1)/2)/FS):
        raise ValueError("Unexpected frame grid")
    ends = starts+FRAME
    before = ends <= ONSET
    entry = (starts >= ONSET) & (ends <= STEADY)
    hold = starts >= STEADY
    return dict(transition=entry, steady=hold, unvoiced=before,
                mixed=~(before | entry | hold))


@dataclass
class Totals:
    clips: int = 0
    frames: int = 0
    detected: int = 0
    adjacent: int = 0
    jumps: int = 0
    joint100: int = 0
    upper100: int = 0
    gains: int = 0
    losses: int = 0
    error1: float = 0.
    error2: float = 0.
    error3: float = 0.

    def add(self, other, *, count_clip=True):
        for field, value in vars(other).items():
            if field == "clips" and not count_clip:
                continue
            setattr(self, field, getattr(self, field)+value)

    def row(self, scored):
        row = {k: v for k, v in vars(self).items() if not k.startswith("error")}
        if not scored:
            return {k: row[k] for k in ("clips", "frames", "detected")}
        row["percent"] = round(100*self.joint100/self.frames, 4)
        for k in (1, 2, 3):
            total = getattr(self, f"error{k}")
            row[f"mae_f{k}"] = round(total/self.detected, 4) if self.detected else None
        return row


def measure(y, reference, region, baseline):
    valid = region & np.isfinite(y).all(axis=1)
    pairs = valid[:-1] & valid[1:]
    jumps = pairs & (abs(np.diff(y, axis=0)) > 350).any(axis=1)
    err = abs(y-reference)
    upper = valid & (err[:, 1:] <= 100).all(axis=1)
    hits = upper & (err[:, 0] <= 100)
    ref_hits = region & baseline
    return Totals(1, int(region.sum()), int(valid.sum()), int(pairs.sum()), int(jumps.sum()),
                  int(hits.sum()), int(upper.sum()), int((hits & ~ref_hits).sum()),
                  int((ref_hits & ~hits).sum()), *err[valid].sum(axis=0))


def accumulate(groups, condition, snr, times, series):
    regions = masks(times)
    reference = condition.reference(times)
    baseline = (abs(series["4.5"]-reference) <= 100).all(axis=1)
    factors = {"all": "all", "snr": str(snr or "clean"), **asdict(condition)}
    for method in METHODS:
        values = series[method]
        if not np.array_equal(np.isfinite(values), np.isfinite(series["4.5"])):
            raise ValueError("Different coverage")
        for region, mask in regions.items():
            scored = region in ("transition", "steady")
            if scored:
                item = measure(values, reference, mask, baseline)
            else:
                detected = mask & np.isfinite(values).all(axis=1)
                item = Totals(1, int(mask.sum()), int(detected.sum()))
            for factor, level in factors.items():
                groups[factor, level, region, method].add(item)
                if scored:
                    # Sum the disjoint regions without creating a boundary edge.
                    groups[factor, level, "voiced", method].add(item, count_clip=region == "transition")


def tables(groups):
    results = dict(summary=[], factors=[], coverage=[])
    for (factor, level, region, method), counts in groups.items():
        base = groups[factor, level, region, "4.5"]
        if (counts.detected != base.detected or counts.adjacent != base.adjacent
                or counts.joint100-base.joint100 != counts.gains-counts.losses):
            raise ArithmeticError("Inconsistent paired measurements")
        scored = region not in ("unvoiced", "mixed")
        key = "summary" if factor in ("all", "snr") else "factors"
        results[key if scored else "coverage"].append(dict(
            factor=factor, level=level, region=region, method=method, **counts.row(scored)))
    return results


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups = defaultdict(Totals)
    for i, (condition, snr, audio) in enumerate(stimuli(), 1):
        times, series = infer(audio)
        accumulate(groups, condition, snr, times, series)
        if i % 120 == 0:
            print(f"Processed {i} stimuli", flush=True)
    for region, n in (("transition", 6), ("steady", 14), ("unvoiced", 6), ("mixed", 4),
                      ("voiced", 20)):
        item = groups["all", "all", region, "4.5"]
        if item.clips != 720 or item.frames != 720*n:
            raise ValueError("Incomplete registered panel")
    results = tables(groups)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results.items():
        write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
