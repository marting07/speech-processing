"""4.8.2: audit changes with identical DP observations, using synthetic data."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_formant_tradeoffs as previous
from scripts import benchmark_consensus_variants as prior
from signal_lab.formant_tradeoffs import ROLES, reconstruct, state
from signal_lab.smoothing_context import BLOCKS, EPS, analyze, segment, variance, widths

MANIFEST = "c0c757c3431329efd91cdd1e2c91853bb8a3cb932a83f9a18d1b519a83258e56"
FACTORS = (*BLOCKS, "guard")


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_tradeoffs_481.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.1 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def verify_tables(tables):
    for name, records in tables.items():
        with (ROOT/f"docs/formant_tradeoffs_{name}_481.csv").open(newline="") as stream:
            for expected, row in zip(csv.DictReader(stream), records, strict=True):
                if expected != {k: str(v) for k, v in row.items()}:
                    raise ArithmeticError(f"4.8.1 parity failure: {name}")


def outcome(values, target):
    return state(*(abs(values-target) <= 100).all(axis=1))


def largest(mapping):
    peak = max(abs(v) for v in mapping.values())
    names = [k for k, v in mapping.items() if peak-abs(v) <= EPS]
    return names[0] if len(names) == 1 else "tie"


def context(a, b, i):
    lo, hi = max(a.start, b.start), min(a.stop, b.stop)
    diff = ((a.hz[lo:hi] != b.hz[lo:hi]) | (a.bw[lo:hi] != b.bw[lo:hi])).any(axis=1)
    indices = np.flatnonzero(diff)+lo
    sides = []
    for j, s in enumerate((a, b)):
        bounds = {("base" if j == 0 else "d")+"_"+key: getattr(s, key)
                  for key in ("start", "stop", "left", "right")}
        sides.append(bounds)
    return dict(**sides[0], **sides[1], left_changed=int(a.start != b.start),
                right_changed=int(a.stop != b.stop),
                prior_distance=int(i-indices[indices < i].max()) if (indices < i).any() else "",
                next_distance=int(indices[indices > i].min()-i) if (indices > i).any() else "")


def explain(row, ref, base, variant, bw):
    i = row["frame"]
    if not (np.array_equal(base.path[i], variant.path[i])
            and np.array_equal(base.orders[i], variant.orders[i])):
        raise ArithmeticError("Not the same central pole triple")
    a = segment(base.measured, bw[0], i)
    b = segment(variant.measured, bw[1], i)
    final = np.stack((base.final[i], variant.final[i]))
    if outcome(final, ref) != row["event"]:
        raise ArithmeticError("Incorrect final event")
    filtered, shared, effects = analyze(a, b, i, final)
    failed_side = 0 if row["event"] == "gain" else 1
    k = int(abs(final[failed_side]-ref).argmax())
    label = {key: row[key] for key in ("config", "frame", "snr", "vowel", "region", "event")}
    detail = []
    for j, role in enumerate(ROLES):
        detail.append(dict(**label, role=role, primary=int(j == k), ref=ref[j],
                           obs=a.hz[i, j], bw=a.bw[i, j], variance=variance(a.bw[i, j]),
                           base_forward=filtered[0, j], d_forward=filtered[1, j],
                           base_final=final[0, j], d_final=final[1, j],
                           base_shared=shared[0, j], d_shared=shared[1, j],
                           delta=final[1, j]-final[0, j],
                           **{key: value[j] for key, value in effects.items()}))
    focus = detail[k]
    frame = dict(**label, role=ROLES[k], **context(a, b, i),
                 filtered=outcome(filtered, ref), shared=outcome(shared, ref),
                 guard_changed=int(np.any(abs(effects["guard"]) > EPS)),
                 largest=largest({key: focus[key] for key in FACTORS}),
                 pass_largest=largest({key: focus[key] for key in ("forward", "backward", "guard")}))
    return frame, detail


def summarize(frames, roles):
    keys = {(r["config"], r["snr"], r["frame"]) for r in frames}
    if (len(keys) != 108 or len(roles) != 324
            or Counter(r["event"] for r in frames) != {"gain": 38, "loss": 70}):
        raise ArithmeticError("Wrong target cohort")
    output = []
    for event in ("gain", "loss"):
        for vowel, level, part in product(("all", *"aeiou"), ("all", "clean", "20", "10"),
                                          ("voiced", "transition", "steady")):
            def selected(r):
                return (event == r["event"] and vowel in ("all", r["vowel"])
                        and level in ("all", r["snr"]) and part in ("voiced", r["region"]))
            group = [r for r in frames if selected(r)]
            if not group:
                continue
            focus = [r for r in roles if r["primary"] and selected(r)]
            if len(group) != len(focus):
                raise ArithmeticError("Incorrect primary role count")
            stats = dict(event=event, vowel=vowel, snr=level, region=part, frames=len(group),
                         configurations=len({r["config"] for r in group}),
                         left_only=sum(r["left_changed"] and not r["right_changed"] for r in group),
                         right_only=sum(r["right_changed"] and not r["left_changed"] for r in group),
                         both=sum(r["left_changed"] and r["right_changed"] for r in group),
                         same=sum(not (r["left_changed"] or r["right_changed"]) for r in group),
                         guard_changed=sum(r["guard_changed"] for r in group))
            for key, choices in (("role", ROLES), ("filtered", previous.STATES),
                                 ("shared", previous.STATES), ("largest", (*FACTORS, "tie")),
                                 ("pass_largest", ("forward", "backward", "guard", "tie"))):
                for choice in choices:
                    stats[key+"_"+choice] = sum(r[key] == choice for r in group)
            for name in (*FACTORS, "forward", "backward", "delta"):
                stats["mean_abs_"+name] = round(float(np.mean([abs(r[name]) for r in focus])), 6)
            output.append(stats)
    return dict(summary=output, frames=frames, roles=roles)


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups, counts, wins = defaultdict(prior.Totals), defaultdict(Counter), Counter()
    cuts, details, frames, roles = defaultdict(list), [], [], []
    expected = product(prior.conditions(), prior.SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(prior.stimuli(), expected, strict=True)):
        if key != (condition, level):
            raise ValueError("Unexpected panel order")
        times, series = prior.infer(audio)
        base, variant, pools = reconstruct(audio, times, series)
        regions = prior.masks(times)
        ref = condition.reference(times)
        snr = str(level or "clean")
        prior.collect(groups, counts, wins, condition, snr, regions, ref, series)
        start = len(details)
        previous.collect(cuts, details, i//len(prior.SNR)+1, condition.vowel, snr,
                         regions, ref, base, variant, pools)
        selected = [r for r in details[start:] if r["event"] in ("gain", "loss")
                    and r["dp_changed"] == "none"]
        if selected:
            bw = (widths(base, pools), widths(variant, pools))
            for row in selected:
                item, values = explain(row, ref[row["frame"]], base, variant, bw)
                frames.append(item)
                roles.extend(values)
        if (i+1) % 120 == 0:
            print(f"Processed {i+1} stimuli", flush=True)
    previous.validate_previous(groups, counts, wins)
    verify_tables(previous.tables(cuts, details, groups, counts))
    result = summarize(frames, roles)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in result.items():
        prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
