"""4.8: paired synthetic benchmark for four independent Consensus variants."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_formant_consensus import verify as verify_previous
from scripts.audit_formant_origins import check_prior, reproduce
from scripts.benchmark_controlled_formants import Totals, digest, masks, measure, write_csv
from signal_lab.consensus_variants import VARIANTS, infer
from signal_lab.controlled_speech import SNR, conditions, stimuli

MANIFEST = "5552a2c72443c1f8a3829104f66c66ccf9fb2d57fa08c23f35662f3a5a04107b"
METHODS = ("4.5", *VARIANTS)
ROLES = ("F1", "F2", "F3")


def verify():
    verify_previous()
    manifest = ROOT/"docs/formant_consensus_476.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.7.6 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen input: {name}")


def individual(y, reference, region, baseline):
    valid = region & np.isfinite(y)
    adjacent = valid[1:] & valid[:-1]
    error = abs(y-reference)
    hit = valid & (error <= 100)
    return Counter(hits=int(hit.sum()), gains=int((hit & ~baseline).sum()),
                   losses=int((region & baseline & ~hit).sum()),
                   jumps=int((adjacent & (abs(np.diff(y)) > 350)).sum()))


def collect(groups, roles, wins, condition, snr, regions, reference, series):
    baseline = abs(series["4.5"]-reference) <= 100
    cuts = tuple(product(("all", snr), ("all", condition.vowel)))
    for name in METHODS:
        y = series[name]
        if not np.array_equal(np.isfinite(y), np.isfinite(series["4.5"])):
            raise ArithmeticError("Different coverage")
        for part in ("transition", "steady"):
            region = regions[part]
            joint = measure(y, reference, region, baseline.all(axis=1))
            single = [individual(y[:, i], reference[:, i], region, baseline[:, i])
                      for i in range(3)]
            wins[name, condition] += joint.gains-joint.losses
            for level, vowel in cuts:
                for label in (part, "voiced"):
                    key = level, vowel, label, name
                    groups[key].add(joint, count_clip=label == part or part == "transition")
                    for role, item in zip(ROLES, single, strict=True):
                        roles[key+(role,)].update(item)


def tables(groups, roles):
    joint_rows, role_rows = [], []
    for (level, vowel, part, name), item in groups.items():
        label = dict(snr=level, vowel=vowel, region=part, method=name)
        base = groups[level, vowel, part, "4.5"]
        clips = (240 if vowel == "all" else 48)*(3 if level == "all" else 1)
        frames = clips*dict(transition=6, steady=14, voiced=20)[part]
        if ((item.clips, item.frames) != (clips, frames)
                or (item.adjacent, item.detected) != (base.adjacent, base.detected)
                or item.joint100-base.joint100 != item.gains-item.losses):
            raise ArithmeticError("Inconsistent paired frame counts")
        row = item.row(True)
        joint_rows.append(dict(**label, **row))
        for i, role in enumerate(ROLES, 1):
            counts = roles[level, vowel, part, name, role]
            control = roles[level, vowel, part, "4.5", role]
            if (counts["hits"]-control["hits"] != counts["gains"]-counts["losses"]
                    or not item.joint100 <= counts["hits"] <= item.detected
                    or not 0 <= counts["jumps"] <= item.jumps):
                raise ArithmeticError("Invalid role counts")
            role_rows.append(dict(**label, role=role, frames=frames, detected=item.detected,
                                  adjacent=item.adjacent, **counts,
                                  percent=round(100*counts["hits"]/frames, 4),
                                  mae_hz=row[f"mae_f{i}"]))
    return joint_rows, role_rows


def decisions(groups, wins):
    base = groups["all", "all", "voiced", "4.5"]
    out = []
    for name in VARIANTS:
        item = groups["all", "all", "voiced", name]
        deltas = [wins[name, condition] for condition in conditions()]
        if sum(deltas) != item.joint100-base.joint100:
            raise ArithmeticError("Configuration deltas mismatch")
        def delta(level, vowel):
            return (groups[level, vowel, "voiced", name].joint100
                    - groups[level, vowel, "voiced", "4.5"].joint100)
        vowel_min = min(delta("all", v) for v in "aeiou")
        level_min = min(delta(s, "all") for s in ("clean", "20", "10"))
        no_mae_loss = all(getattr(item, f"error{i}") <= getattr(base, f"error{i}")
                          for i in (1, 2, 3))
        passes = (sum(deltas) > 0 and item.jumps <= base.jumps and no_mae_loss
                  and vowel_min >= 0 and level_min >= 0)
        out.append(dict(method=name, better=sum(x > 0 for x in deltas),
                        same=deltas.count(0), worse=sum(x < 0 for x in deltas),
                        net=sum(deltas), jump_delta=item.jumps-base.jumps,
                        no_mae_loss=int(no_mae_loss), min_vowel_delta=vowel_min,
                        min_snr_delta=level_min, replicate=int(passes)))
    return out


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    previous, groups = defaultdict(Totals), defaultdict(Totals)
    roles, wins = defaultdict(Counter), Counter()
    expected = product(conditions(), SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(stimuli(), expected, strict=True), 1):
        if key != (condition, level):
            raise ValueError("Unexpected panel order")
        times, series = infer(audio)
        reference = condition.reference(times)
        regions = masks(times)
        snr = str(level or "clean")
        reproduce(previous, condition, snr, regions, series["4.5"], reference)
        collect(groups, roles, wins, condition, snr, regions, reference, series)
        if i % 120 == 0:
            print(f"Processed {i} stimuli", flush=True)
    check_prior(previous)
    joint, individual_rows = tables(groups, roles)
    if len(joint) != 360 or len(individual_rows) != 1080:
        raise ArithmeticError("Incomplete panel")
    for (level, vowel, part, name), item in groups.items():
        if name != "4.5" or (level != "all" and vowel != "all"):
            continue
        key = ("vowel", vowel) if vowel != "all" else ("all" if level == "all" else "snr", level)
        if item.row(True) != previous[key+(part,)].row(True):
            raise ArithmeticError("Baseline aggregation mismatch")
    decision = decisions(groups, wins)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in (("joint", joint), ("roles", individual_rows), ("decision", decision)):
        write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
