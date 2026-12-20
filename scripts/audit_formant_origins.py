"""Stage 4.7.1: paired synthetic F2/F3 error attribution, frozen tracker only."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_controlled_formants as prior
from signal_lab.controlled_speech import SNR, conditions, stimuli
from signal_lab.formant_origins import FAILURES, diagnose, replay

MANIFEST = "ccc76a1bf5a931c344b7757bd5e9092263f14fa6c73849f15d944d896b28463c"


def verify():
    prior.verify()
    manifest = ROOT/"docs/formant_controlled_47.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.7 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def reproduce(groups, condition, snr, regions, y, reference):
    """Accumulate just the original 4.5 rows, with the 4.7 metric functions."""
    factors = {"all": "all", "snr": snr, **asdict(condition)}
    baseline = (abs(y-reference) <= 100).all(axis=1)
    for region, mask in regions.items():
        scored = region in ("transition", "steady")
        if scored:
            counts = prior.measure(y, reference, mask, baseline)
        else:
            found = mask & np.isfinite(y).all(axis=1)
            counts = prior.Totals(1, int(mask.sum()), int(found.sum()))
        for factor, value in factors.items():
            groups[factor, str(value), region].add(counts)
            if scored:
                groups[factor, str(value), "voiced"].add(counts, count_clip=region == "transition")


def check_prior(groups):
    remaining = dict(groups)
    for table in ("summary", "factors", "coverage"):
        with (ROOT/f"docs/formant_controlled_{table}_47.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] != "4.5":
                    continue
                key = row["factor"], row["level"], row["region"]
                counts = remaining.pop(key).row(table != "coverage")
                if any(row[k] != str(v) for k, v in counts.items()):
                    raise ValueError(f"4.7 parity failure: {key}")
    if remaining:
        raise ValueError("Unexpected 4.7 rows")


def record(x, clean):
    """One observation per role; 'new' is conditional on a clean hit."""
    detected = bool(np.isfinite(x.error))
    c = Counter(frames=1, detected=int(detected), feasible=int(x.feasible),
                local=int(x.local), dp=int(x.dp), final=int(x.final),
                dp_gains=int(x.dp and not x.local), dp_losses=int(x.local and not x.dp),
                smooth_gains=int(x.final and not x.dp), smooth_losses=int(x.dp and not x.final),
                abs_error=x.error if detected else 0.,
                clean_hits=int(clean.final), new=int(clean.final and not x.final),
                persistent=int(not clean.final and not x.final),
                recovered=int(not clean.final and x.final))
    if not x.final and x.reason:
        c[x.reason] += 1
        if clean.final:
            c["new_"+x.reason] += 1
    return c


def collect(groups, condition, snr, regions, fit, frames, reference, clean):
    for region in ("transition", "steady"):
        for i in np.flatnonzero(regions[region]):
            out = diagnose(frames[i], reference[i], fit.local[i], fit.measured[i], fit.smoothed[i])
            if snr == "clean":
                clean[i] = out
            for role, result in out.items():
                counts = record(result, clean[i][role])
                if role == "joint":
                    counts["incompatible"] = int(out["F2"].feasible and out["F3"].feasible
                                                 and not result.feasible)
                for vowel, part in product(("all", condition.vowel), ("voiced", region)):
                    groups[snr, vowel, part, role].update(counts)


def tables(groups):
    rows = dict(stages=[], failures=[], paired=[])
    for (snr, vowel, part, role), c in groups.items():
        label = dict(snr=snr, vowel=vowel, region=part, role=role)
        n = (240 if vowel == "all" else 48)*dict(transition=6, steady=14, voiced=20)[part]
        if (c["frames"] != n or c["final"]+c["persistent"]+c["new"] != n
                or c["final"] != c["clean_hits"]+c["recovered"]-c["new"]
                or c["dp"] != c["local"]+c["dp_gains"]-c["dp_losses"]
                or c["final"] != c["dp"]+c["smooth_gains"]-c["smooth_losses"]):
            raise ArithmeticError(f"Accounting mismatch: {label}")
        fields = ("frames", "detected", "feasible", "local", "dp", "final",
                  "dp_gains", "dp_losses", "smooth_gains", "smooth_losses")
        mae = round(c["abs_error"]/c["detected"], 4) if role != "joint" and c["detected"] else ""
        rows["stages"].append(dict(**label, **{k: c[k] for k in fields}, mae_hz=mae,
                                   incompatible=c["incompatible"] if role == "joint" else ""))
        if role == "joint":
            continue
        causes = {k: c[k] for k in FAILURES}
        new = {k: c["new_"+k] for k in FAILURES}
        if (sum(causes.values()) != n-c["final"] or sum(new.values()) != c["new"]
                or c["smooth_loss"] != c["smooth_losses"]):
            raise ArithmeticError(f"Attribution mismatch: {label}")
        rows["failures"].append(dict(**label, frames=n, failed=n-c["final"], **causes))
        if snr != "clean":
            rows["paired"].append(dict(**label, frames=n, clean_hits=c["clean_hits"],
                                       persistent=c["persistent"], recovered=c["recovered"],
                                       new=c["new"], **new))
    return rows


def run(output):
    if output.exists():
        raise FileExistsError("Choose a fresh directory")
    verify()
    groups = defaultdict(Counter)
    previous = defaultdict(prior.Totals)
    expected = product(conditions(), SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(stimuli(), expected, strict=True), 1):
        if key != (condition, level):
            raise ValueError("Unpaired synthetic conditions")
        if level is None:
            clean = {}
        snr = str(level or "clean")
        fit, frames = replay(audio)
        regions = prior.masks(fit.times)
        reference = condition.reference(fit.times)
        reproduce(previous, condition, snr, regions, fit.smoothed, reference)
        collect(groups, condition, snr, regions, fit, frames, reference, clean)
        if i % 120 == 0:
            print(f"Processed {i} stimuli", flush=True)
    check_prior(previous)
    results = tables(groups)
    for level in SNR:
        snr = str(level or "clean")
        for part in ("transition", "steady", "voiced"):
            if groups[snr, "all", part, "joint"]["final"] != previous["snr", snr, part].upper100:
                raise ArithmeticError("Joint hit mismatch")
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results.items():
        prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
