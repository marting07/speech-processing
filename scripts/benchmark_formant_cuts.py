"""4.8.3: paired reset-policy comparison on the complete synthetic panel."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_smoothing_context as context
from scripts import benchmark_consensus_variants as prior
from signal_lab.formant_cuts import POLICIES, compare
from signal_lab.formant_tradeoffs import ROLES, reconstruct
from signal_lab.smoothing_context import widths

MANIFEST = "67e0247d91e9e94a007bb53027dd95a5a81ebe07492acb347e07190195c49cd4"
PATHS = ("4.5", "D")


def verify():
    context.verify()
    manifest = ROOT/"docs/formant_context_482.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.2 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def infer(audio):
    times, series = prior.infer(audio)
    base, variant, pools = reconstruct(audio, times, series)
    paths = {}
    for name, trace in zip(PATHS, (base, variant), strict=True):
        paths[name] = compare(trace.measured, widths(trace, pools))
        if not np.array_equal(paths[name]["shared"].final, series[name], equal_nan=True):
            raise ArithmeticError("Shared reset replay mismatch")
    return times, series, paths


def collect(groups, counts, wins, condition, level, regions, ref, paths):
    for name, outputs in paths.items():
        base = outputs["shared"]
        hits = abs(base.final-ref) <= 100
        for policy, path in outputs.items():
            for part in ("transition", "steady"):
                region = regions[part]
                adjacent = region[1:] & region[:-1]
                joint = prior.measure(path.final, ref, region, hits.all(axis=1))
                wins[name, policy, condition] += joint.gains-joint.losses
                extra = Counter(fallback=int((path.fallback & region).sum()),
                                new_fallback=int((path.fallback & ~base.fallback & region).sum()),
                                removed_fallback=int((~path.fallback & base.fallback & region).sum()))
                single = []
                for j in range(3):
                    item = prior.individual(path.final[:, j], ref[:, j], region, hits[:, j])
                    item["resets"] = int(path.resets[adjacent, j].sum())
                    single.append(item)
                for s, v, r in product(("all", level), ("all", condition.vowel), (part, "voiced")):
                    key = (name, policy, s, v, r)
                    groups[key].add(joint, count_clip=r == part or part == "transition")
                    counts[key].update(extra)
                    for role, item in zip(ROLES, single, strict=True):
                        counts[key+(role,)].update(item)


def tables(groups, counts):
    joint, roles = [], []
    for key, totals in groups.items():
        name, policy, level, vowel, part = key
        shared = (name, "shared", level, vowel, part)
        base = groups[shared]
        extra = counts[key]
        clips = (240 if vowel == "all" else 48)*(3 if level == "all" else 1)
        frames = clips*dict(transition=6, steady=14, voiced=20)[part]
        if ((totals.clips, totals.frames) != (clips, frames)
                or (totals.detected, totals.adjacent) != (base.detected, base.adjacent)
                or totals.joint100-base.joint100 != totals.gains-totals.losses
                or extra["fallback"]-counts[shared]["fallback"]
                != extra["new_fallback"]-extra["removed_fallback"]):
            raise ArithmeticError("Inconsistent joint panel")
        label = dict(path=name, policy=policy, snr=level, vowel=vowel, region=part)
        row = totals.row(True)
        joint.append(dict(**label, **row, **extra))
        for j, role in enumerate(ROLES, 1):
            a, b = counts[key+(role,)], counts[shared+(role,)]
            if (a["hits"]-b["hits"] != a["gains"]-a["losses"]
                    or not totals.joint100 <= a["hits"] <= totals.detected
                    or not 0 <= a["resets"] <= b["resets"] <= totals.adjacent
                    or not 0 <= a["jumps"] <= totals.jumps):
                raise ArithmeticError("Inconsistent role panel")
            roles.append(dict(**label, role=role, frames=frames, detected=totals.detected,
                              adjacent=totals.adjacent, **a, mae_hz=row[f"mae_f{j}"]))
    if len(joint) != 432 or len(roles) != 1296:
        raise ArithmeticError("Incomplete policy panel")
    return joint, roles


def decisions(groups, counts, wins):
    rows = []
    for name, policy in product(PATHS, POLICIES[1:]):
        def key(p, level="all", vowel="all"):
            return (name, p, level, vowel, "voiced")

        def delta(level, vowel):
            return (groups[key(policy, level, vowel)].joint100
                    - groups[key("shared", level, vowel)].joint100)

        a, b = key(policy), key("shared")
        changes = [wins[name, policy, c] for c in prior.conditions()]
        net = delta("all", "all")
        if sum(changes) != net:
            raise ArithmeticError("Configuration mismatch")
        vowel_min = min(delta("all", v) for v in "aeiou")
        level_min = min(delta(s, "all") for s in ("clean", "20", "10"))
        jump = groups[a].jumps-groups[b].jumps
        fallback = counts[a]["fallback"]-counts[b]["fallback"]
        role_jump = max(counts[a+(k,)]["jumps"]-counts[b+(k,)]["jumps"] for k in ROLES)
        mae_ok = all(getattr(groups[a], f"error{j}") <= getattr(groups[b], f"error{j}")
                     for j in (1, 2, 3))
        replicate = (net > 0 and min(vowel_min, level_min) >= 0 and mae_ok
                     and max(jump, role_jump, fallback) <= 0)
        rows.append(dict(path=name, policy=policy, better=sum(x > 0 for x in changes),
                         same=changes.count(0), worse=sum(x < 0 for x in changes), net=net,
                         min_vowel_delta=vowel_min, min_snr_delta=level_min, no_mae_loss=int(mae_ok),
                         jump_delta=jump, max_role_jump_delta=role_jump,
                         fallback_delta=fallback, replicate=int(replicate)))
    return rows


def revisit(rows, paths, ref):
    for row in rows:
        i = int(row["frame"])
        for policy in POLICIES:
            values = np.stack([paths[name][policy].final[i] for name in PATHS])
            row[policy] = context.outcome(values, ref[i])
        if row["shared"] != row["event"]:
            raise ArithmeticError("4.8.2 event mismatch")


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    cohort = defaultdict(list)
    with (ROOT/"docs/formant_context_frames_482.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            cohort[int(row["config"]), row["snr"]].append(
                {k: row[k] for k in ("config", "frame", "snr", "vowel", "region", "event", "role")})
    frozen = defaultdict(prior.Totals), defaultdict(Counter), Counter()
    results = defaultdict(prior.Totals), defaultdict(Counter), Counter()
    events = []
    expected = product(prior.conditions(), prior.SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(prior.stimuli(), expected, strict=True)):
        if key != (condition, level):
            raise ArithmeticError("Unexpected stimulus order")
        times, series, paths = infer(audio)
        ref, regions = condition.reference(times), prior.masks(times)
        snr = str(level or "clean")
        prior.collect(*frozen, condition, snr, regions, ref, series)
        collect(*results, condition, snr, regions, ref, paths)
        rows = cohort.get((i//len(prior.SNR)+1, snr), [])
        revisit(rows, paths, ref)
        events.extend(rows)
        if (i+1) % 120 == 0:
            print(f"Processed {i+1} stimuli", flush=True)
    context.previous.validate_previous(*frozen)
    if Counter(row["shared"] for row in events) != {"loss": 70, "gain": 38}:
        raise ArithmeticError("Incomplete 4.8.2 cohort")
    joint, roles = tables(*results[:2])
    decision = decisions(*results)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in (("joint", joint), ("roles", roles), ("decision", decision), ("events", events)):
        prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
