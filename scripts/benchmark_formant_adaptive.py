"""4.6: paired formant tracking benchmark; aggregate CSV only."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_formant_tracking as frozen
from scripts.audit_formant_costs import verify as verify_previous
from scripts.benchmark_pitch import mix
from signal_lab.formant_adaptive import VARIANTS, track
from signal_lab.formant_assignment import contained
from signal_lab.vocal_tract import FS, VOWELS, synthesize
from signal_lab.vowel_space import FRAME, HOP, token

MANIFEST = "5270197d4ce57dcd793c88b5ca9fe97c786e81c9ff479e4b942d9c36c2a55837"
METHODS = (*frozen.METHODS, *(k+"_dp" for k in VARIANTS), *VARIANTS)


def verify():
    verify_previous()
    raw = (ROOT/"docs/formant_costs_453.sha256").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Changed 4.5.3 manifest")
    for line in raw.decode().splitlines():
        expected, name = line.split("  ")
        if sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed frozen file: {name}")


def infer(audio):
    original = frozen.track(audio)
    adaptive = track(audio)
    if not np.array_equal(original.times, adaptive.times):
        raise ValueError("Frame grid mismatch")
    series = dict(frozen.trajectories(original))
    for key, result in adaptive.variants.items():
        series[key+"_dp"] = result.measured
        series[key] = result.smoothed
    expected = np.isfinite(original.measured)
    if any(not np.array_equal(np.isfinite(y), expected) for y in series.values()):
        raise ValueError("Unpaired coverage")
    return original.times, series


def score(groups, kind, snr, series, truth=None, mask=None):
    for method in METHODS:
        y = series[method]
        selected = np.ones(len(y), bool) if mask is None else mask
        valid = selected & np.isfinite(y).all(axis=1)
        adjacent = valid[:-1] & valid[1:]
        jumps = adjacent & (abs(np.diff(y, axis=0)) > 350).any(axis=1)
        err = None if truth is None else abs(y[valid]-truth[valid])
        groups[kind, snr, method].append((selected.sum(), valid.sum(), adjacent.sum(),
                                         jumps.sum(), err))


def rows(groups):
    for (kind, snr, method), items in groups.items():
        n, ok, pairs, jumps = (sum(x[k] for x in items) for k in range(4))
        err = None if items[0][-1] is None else np.vstack([x[-1] for x in items])
        yield dict(group=kind, snr=snr, method=method, clips=len(items), frames=n,
                   detected=ok, adjacent=pairs, jumps=jumps,
                   joint100=None if err is None else int((err <= 100).all(axis=1).sum()),
                   **{f"mae_f{k+1}": round(float(err[:, k].mean()), 3)
                      if ok and err is not None else None for k in range(3)})


def synthetic():
    groups = defaultdict(list)
    for kind, snr, audio, ref in frozen.synthetic():
        times, series = infer(audio)
        score(groups, kind, snr, series, ref.frequencies(times))
    return list(rows(groups))


def step_masks(n, boundary):
    starts = np.arange(n)*HOP
    left = starts+FRAME <= boundary
    right = starts >= boundary
    near = np.zeros(n, dtype=bool)
    near[np.flatnonzero(left)[-2:]] = True
    near[np.flatnonzero(right)[:2]] = True
    return near, (left | right) & ~near


def transitions():
    groups = defaultdict(list)
    vowels = list(VOWELS.values())
    clips = [synthesize(v, f0=159, seconds=.25)[0].samples for v in vowels]
    for i, a in enumerate(clips):
        for j, b in enumerate(clips):
            if i == j:
                continue
            for snr in (None, 20):
                audio = mix(np.concatenate((a, b)), 460000+5*i+j, snr)
                times, series = infer(audio)
                truth = np.where(times[:, None] < len(a)/FS, vowels[i], vowels[j])
                for kind, mask in zip(("near", "far"), step_masks(len(times), len(a)), strict=True):
                    score(groups, kind, str(snr or "clean"), series, truth, mask)
    return list(rows(groups))


def development():
    groups, errors = defaultdict(list), defaultdict(list)
    counts, joint = Counter(), Counter()
    for audio, ref in frozen.development(ROOT/"trained_models/private_vowels_431"):
        times, series = infer(audio)
        score(groups, "dev", "original", series)
        if ref is None:
            continue
        inside = contained(times, ref)
        medians = {m: token(y[inside]) for m, y in series.items()}
        for k, target in enumerate(ref.hz):
            if target is None:
                continue
            counts[k] += 1
            for m, hz in medians.items():
                if hz is not None:
                    errors[m, k].append(abs(hz[k]-target))
        if None in ref.hz[1:] or medians["measured"] is None:
            continue
        hits = {m: abs(hz[1:]-ref.hz[1:]) <= 100 for m, hz in medians.items()}
        if not hits["local"].all() or hits["measured"].sum() == 1:
            continue
        kind = "control" if hits["measured"].all() else "lost"
        joint[kind] += 1
        for m, hit in hits.items():
            joint[kind, m] += int(hit.all())
    if (joint["lost"], joint["control"]) != (2, 6):
        raise ValueError("Changed joint panel")
    nuclei = []
    for method in METHODS:
        for k in range(3):
            err = errors[method, k]
            nuclei.append(dict(method=method, formant=k+1, references=counts[k], measured=len(err),
                               mae_hz=round(float(np.mean(err)), 3) if err else None,
                               median_hz=round(float(np.median(err)), 3) if err else None,
                               within100=sum(v <= 100 for v in err)))
    paired = [dict(method=m, group=g, nuclei=joint[g], both_hit=joint[g, m])
              for m in METHODS for g in ("lost", "control")]
    return dict(development=list(rows(groups)), nuclei=nuclei, paired=paired)


def check_frozen(name, results):
    with (ROOT/f"docs/formant_tracking_{name}_45.csv").open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    actual = [{k: "" if v is None else str(v) for k, v in row.items()}
              for row in results if row["method"] in frozen.METHODS]
    if actual != expected:
        raise ValueError(f"4.5 mismatch: {name}")


def decision(tables):
    def stats(m):
        syn = [r for r in tables["synthetic"] if r["method"] == m]
        real = next(r for r in tables["development"] if r["method"] == m)
        mae = [r["mae_hz"] for r in tables["nuclei"] if r["method"] == m]
        hits = {r["group"]: r["both_hit"] for r in tables["paired"] if r["method"] == m}
        return dict(joint100=sum(r["joint100"] for r in syn),
                    clean=sum(r["joint100"] for r in syn if r["snr"] == "clean"),
                    jumps=real["jumps"], mae_f2=mae[1], mae_f3=mae[2], **hits)
    ref = stats("smoothed")
    for m in VARIANTS:
        s = stats(m)
        passed = (s["joint100"] > ref["joint100"] and s["clean"] >= ref["clean"]
                  and s["jumps"] <= ref["jumps"] and s["control"] == 6 and s["lost"] >= 1
                  and all(s[key] <= ref[key] for key in ("mae_f2", "mae_f3")))
        yield dict(method=m, **s, candidate=int(passed))


def run(output, synthetic_only=False):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    tables = dict(synthetic=synthetic(), transitions=transitions())
    check_frozen("synthetic", tables["synthetic"])
    if not synthetic_only:
        tables.update(development())
        for name in ("development", "nuclei"):
            check_frozen(name, tables[name])
        tables["decision"] = list(decision(tables))
    verify()
    output.mkdir(mode=0o700)
    for name, table in tables.items():
        frozen.write_csv(output/f"{name}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--synthetic-only", action="store_true")
    run(**vars(parser.parse_args()))
