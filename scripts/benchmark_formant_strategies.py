"""4.6.1: paired development and synthetic comparisons, no fitting."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_formant_adaptive as previous
from scripts import benchmark_formant_tracking as frozen
from scripts.benchmark_pitch import mix
from signal_lab.formant_assignment import contained
from signal_lab.formant_strategies import METHODS, track
from signal_lab.vocal_tract import FS, VOWELS, synthesize
from signal_lab.vowel_space import token

MANIFEST = "8e4f70dae61bcda3db9e1eea75c74d8fd064bc9e320c90efe86c19a462d5291c"
NEW = (*(key+"_dp" for key in METHODS), *METHODS)


def verify():
    previous.verify()
    raw = (ROOT/"docs/formant_adaptive_46.sha256").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Changed 4.6 manifest")
    for line in raw.decode().splitlines():
        expected, name = line.split("  ")
        if sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed frozen file: {name}")


def infer(audio, diagnostics):
    base = frozen.track(audio)
    result = track(audio)
    if not np.array_equal(result.times, base.times):
        raise ValueError("Frame grid changed")
    valid = np.isfinite(base.measured).all(axis=1)
    series = {}
    for key, variant in result.variants.items():
        series[key+"_dp"] = variant.measured
        series[key] = variant.smoothed
    for y in series.values():
        if not np.array_equal(np.isfinite(y), np.isfinite(base.measured)):
            raise ValueError("Unpaired coverage")
    edges = valid[:-1] & valid[1:]
    if not np.array_equal(edges, np.isfinite(result.weights).all(axis=1)):
        raise ValueError("Inconsistent edge mask")
    diagnostics.update(clips=1, detected=int(valid.sum()), adjacent=int(edges.sum()),
                       cuts=int(result.cuts.sum()), disagree=int(result.disagree.sum()),
                       local_wins=int(result.local_wins.sum()))
    for k, total in enumerate(result.weights[edges].sum(axis=0), 1):
        diagnostics[f"weight_f{k}"] += total
    return base, series


def score(groups, kind, snr, series, truth=None, mask=None):
    for method, y in series.items():
        selected = np.ones(len(y), bool) if mask is None else mask
        valid = selected & np.isfinite(y).all(axis=1)
        adjacent = valid[:-1] & valid[1:]
        jumps = adjacent & (abs(np.diff(y, axis=0)) > 350).any(axis=1)
        err = None if truth is None else abs(y[valid]-truth[valid])
        groups[kind, snr, method].append((selected.sum(), valid.sum(), adjacent.sum(),
                                          jumps.sum(), err))


def synthetic(diagnostics):
    groups = defaultdict(list)
    for kind, snr, audio, ref in frozen.synthetic():
        base, series = infer(audio, diagnostics[kind, snr])
        score(groups, kind, snr, series, ref.frequencies(base.times))
    return list(previous.rows(groups))


def transitions(diagnostics):
    groups = defaultdict(list)
    vowels = list(VOWELS.values())
    clips = [synthesize(v, f0=159, seconds=.25)[0].samples for v in vowels]
    for i, a in enumerate(clips):
        for j, b in enumerate(clips):
            if i == j:
                continue
            for snr in (None, 20):
                label = str(snr or "clean")
                audio = mix(np.concatenate((a, b)), 460000+5*i+j, snr)
                base, series = infer(audio, diagnostics["steps", label])
                truth = np.where(base.times[:, None] < len(a)/FS, vowels[i], vowels[j])
                masks = previous.step_masks(len(base.times), len(a))
                for kind, mask in zip(("near", "far"), masks, strict=True):
                    score(groups, kind, label, series, truth, mask)
    return list(previous.rows(groups))


def development(diagnostics):
    groups, errors = defaultdict(list), defaultdict(list)
    counts, paired = Counter(), Counter()
    for audio, ref in frozen.development(ROOT/"trained_models/private_vowels_431"):
        base, series = infer(audio, diagnostics["dev", "original"])
        score(groups, "dev", "original", series)
        if ref is None:
            continue
        inside = contained(base.times, ref)
        medians = {m: token(y[inside]) for m, y in series.items()}
        for k, target in enumerate(ref.hz):
            if target is not None:
                counts[k] += 1
                for m, hz in medians.items():
                    if hz is not None:
                        errors[m, k].append(abs(hz[k]-target))
        dp = token(base.measured[inside])
        if dp is None or None in ref.hz[1:]:
            continue
        local = token(base.local[inside])
        def hits(hz):
            return abs(hz[1:]-ref.hz[1:]) <= 100
        if not hits(local).all() or hits(dp).sum() == 1:
            continue
        kind = "control" if hits(dp).all() else "lost"
        paired[kind] += 1
        for m, hz in medians.items():
            paired[kind, m] += int(hits(hz).all())
    nuclei = []
    for m in NEW:
        for k in range(3):
            err = errors[m, k]
            nuclei.append(dict(method=m, formant=k+1, references=counts[k], measured=len(err),
                               mae_hz=round(float(np.mean(err)), 3) if err else None,
                               median_hz=round(float(np.median(err)), 3) if err else None,
                               within100=sum(v <= 100 for v in err)))
    joint = [dict(method=m, group=g, nuclei=paired[g], both_hit=paired[g, m])
             for m in NEW for g in ("lost", "control")]
    return dict(development=list(previous.rows(groups)), nuclei=nuclei, paired=joint)


def combine(name, rows):
    """Reuse locked historical measurements only after checking paired support."""
    with (ROOT/f"docs/formant_adaptive_{name}_46.csv").open(newline="") as stream:
        old = list(csv.DictReader(stream))
    keys = ("group", "snr", "formant", "clips", "frames", "detected", "adjacent",
            "references", "measured", "nuclei")
    def signature(records, method):
        return sorted(tuple(str(r[k]) for k in keys if k in r)
                      for r in records if r["method"] == method)
    expected = signature(old, "smoothed")
    if not expected or any(signature(rows, m) != expected for m in NEW):
        raise ValueError(f"Coverage changed: {name}")
    return old+rows


def decisions(tables):
    def stats(m):
        syn = [r for r in tables["synthetic"] if r["method"] == m]
        dev = next(r for r in tables["development"] if r["method"] == m)
        mae = {int(r["formant"]): float(r["mae_hz"]) for r in tables["nuclei"] if r["method"] == m}
        hits = {r["group"]: int(r["both_hit"]) for r in tables["paired"] if r["method"] == m}
        return dict(joint100=sum(int(r["joint100"]) for r in syn),
                    clean=sum(int(r["joint100"]) for r in syn if r["snr"] == "clean"),
                    jumps=int(dev["jumps"]), mae_f2=mae[2], mae_f3=mae[3], **hits)
    ref, a = stats("smoothed"), stats("A")
    for m in METHODS:
        s = stats(m)
        passed = (s["joint100"] > ref["joint100"] and s["clean"] >= ref["clean"]
                  and s["jumps"] <= ref["jumps"] and s["control"] == 6 and s["lost"] >= 1
                  and all(s[k] <= ref[k] for k in ("mae_f2", "mae_f3")))
        yield dict(method=m, **s, hits_vs_A=s["joint100"]-a["joint100"],
                   jumps_vs_A=s["jumps"]-a["jumps"], candidate=int(passed))


def run(output, synthetic_only=False):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    diagnostics = defaultdict(Counter)
    tables = dict(synthetic=synthetic(diagnostics), transitions=transitions(diagnostics))
    if not synthetic_only:
        tables.update(development(diagnostics))
    tables = {name: combine(name, records) for name, records in tables.items()}
    if not synthetic_only:
        tables["decision"] = list(decisions(tables))
    tables["diagnostics"] = []
    for (kind, snr), stats in diagnostics.items():
        for k in ("weight_f1", "weight_f2", "weight_f3"):
            stats[k] = round(float(stats[k]/stats["adjacent"]), 6) if stats["adjacent"] else None
        tables["diagnostics"].append(dict(group=kind, snr=snr, **stats))
    verify()
    output.mkdir(mode=0o700)
    for name, records in tables.items():
        frozen.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--synthetic-only", action="store_true")
    run(**vars(parser.parse_args()))
