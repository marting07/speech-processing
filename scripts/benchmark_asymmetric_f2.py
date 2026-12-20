"""4.8.5: paired synthetic evaluation of asymmetric F2 smoothing."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_formant_history as history
from scripts import benchmark_formant_cuts as cuts
from signal_lab.asymmetric_f2 import validated
from signal_lab.formant_history import exposure

prior = cuts.prior
MANIFEST = "cccaefa66112be50aad59dea682e3e6541730cbfab72415908c7c168db082a76"
CONTROLS = ("shared", "spare_f2")


def verify():
    history.verify()
    manifest = ROOT/"docs/formant_history_484.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.4 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def infer(audio):
    times, traces = history.infer(audio)
    paths = {}
    for name, trace in traces.items():
        paths[name] = {k: trace[2][k] for k in CONTROLS}
        paths[name]["asymmetric"] = validated(trace)
    return times, traces, paths


def contexts(groups, name, level, vowel, part, trace, paths, region, ref):
    base, keep = trace[3:5]
    y = paths["asymmetric"].final
    for i in np.flatnonzero(region & np.isfinite(y).all(axis=1)):
        kind = exposure(base, keep, i)
        for control in CONTROLS:
            old = paths[control].final[i]
            counts = Counter(frames=1, guard=int(paths["asymmetric"].fallback[i]))
            counts["joint_"+history.joint(old, y[i], ref[i])] = 1
            counts["f2_"+history.outcome(old[1], y[i, 1], ref[i, 1])] = 1
            counts["error_delta"] = abs(y[i, 1]-ref[i, 1])-abs(old[1]-ref[i, 1])
            groups[name, control, "panel", kind].update(counts)
            if (level, vowel, part) == ("10", "i", "transition"):
                groups[name, control, "i10_transition", kind].update(counts)


def context_rows(groups):
    rows = []
    for (name, control, cohort, kind), c in sorted(groups.items()):
        row = dict(path=name, control=control, cohort=cohort, context=kind,
                   detected=c["frames"], fallback=c["guard"])
        for metric in ("joint", "f2"):
            values = {metric+"_"+e: c[metric+"_"+e] for e in history.EVENTS}
            if sum(values.values()) != c["frames"]:
                raise ArithmeticError("Incomplete context counts")
            row.update(values)
        row["mae_f2_delta"] = round(c["error_delta"]/c["frames"], 6)
        rows.append(row)
    return rows


def decision(groups, counts, wins, name):
    def key(p, level="all", vowel="all"):
        return (name, p, level, vowel, "voiced")

    def delta(level, vowel):
        return (groups[key("asymmetric", level, vowel)].joint100
                - groups[key("shared", level, vowel)].joint100)

    a, b = key("asymmetric"), key("shared")
    changes = [wins[name, "asymmetric", c] for c in prior.conditions()]
    net = delta("all", "all")
    if len(changes) != 240 or sum(changes) != net:
        raise ArithmeticError("Configuration mismatch")
    vowel_min = min(delta("all", v) for v in "aeiou")
    level_min = min(delta(s, "all") for s in ("clean", "20", "10"))
    jump = groups[a].jumps-groups[b].jumps
    fallback = counts[a]["fallback"]-counts[b]["fallback"]
    role_jump = max(counts[a+(k,)]["jumps"]-counts[b+(k,)]["jumps"] for k in cuts.ROLES)
    mae_ok = all(getattr(groups[a], f"error{j}") <= getattr(groups[b], f"error{j}")
                 for j in (1, 2, 3))
    replicate = (net > 0 and min(vowel_min, level_min) >= 0 and mae_ok
                 and max(jump, role_jump, fallback) <= 0)
    return dict(path=name, better=sum(x > 0 for x in changes), same=changes.count(0),
                worse=sum(x < 0 for x in changes), net=net, min_vowel_delta=vowel_min,
                min_snr_delta=level_min, no_mae_loss=int(mae_ok), jump_delta=jump,
                max_role_jump_delta=role_jump, fallback_delta=fallback, replicate=int(replicate))


def validate_context(rows, groups, counts):
    for name, control, cohort in product(cuts.PATHS, CONTROLS, ("panel", "i10_transition")):
        selected = [r for r in rows if (r["path"], r["control"], r["cohort"]) == (name, control, cohort)]
        suffix = ("all", "all", "voiced") if cohort == "panel" else ("10", "i", "transition")
        a, b = (name, "asymmetric", *suffix), (name, control, *suffix)
        if sum(r["detected"] for r in selected) != groups[a].detected:
            raise ArithmeticError("Incomplete context partition")
        for metric, delta in (("joint", groups[a].joint100-groups[b].joint100),
                              ("f2", counts[a+("F2",)]["hits"]-counts[b+("F2",)]["hits"])):
            if sum(r[metric+"_gain"]-r[metric+"_loss"] for r in selected) != delta:
                raise ArithmeticError("Unpaired context comparison")


def validate_history(output, frozen):
    groups, frames, edges = frozen
    folder = output/"replay484"
    folder.mkdir(mode=0o700)
    for name, rows in (("summary", history.summarize(groups)), ("frames", frames), ("edges", edges)):
        prior.write_csv(folder/f"{name}.csv", rows)
    for line in (ROOT/"docs/formant_history_outputs_484.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(folder/name) != expected:
            raise ArithmeticError(f"4.8.4 parity failure: {name}")


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    results = defaultdict(prior.Totals), defaultdict(Counter), Counter()
    frozen = defaultdict(Counter), [], []
    detail = defaultdict(Counter)
    expected = product(prior.conditions(), prior.SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(prior.stimuli(), expected, strict=True)):
        if key != (condition, level):
            raise ArithmeticError("Unexpected stimulus order")
        times, traces, paths = infer(audio)
        ref, regions = condition.reference(times), prior.masks(times)
        snr = str(level or "clean")
        cuts.collect(*results, condition, snr, regions, ref, paths)
        for name, trace in traces.items():
            for part in ("transition", "steady"):
                label = dict(path=name, config=i//len(prior.SNR)+1, vowel=condition.vowel,
                             snr=snr, region=part)
                history.collect(*frozen, label, trace, regions[part], ref)
                contexts(detail, name, snr, condition.vowel, part, trace, paths[name], regions[part], ref)
        if (i+1) % 120 == 0:
            print(f"Processed {i+1} stimuli", flush=True)
    joint, roles = cuts.tables(*results[:2])
    rows = context_rows(detail)
    validate_context(rows, *results[:2])
    decisions = [decision(*results, name) for name in cuts.PATHS]
    output.mkdir(mode=0o700)
    validate_history(output, frozen)
    verify()
    for name, records in (("joint", joint), ("roles", roles), ("context", rows), ("decision", decisions)):
        prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
