"""4.8.8: paired Consensus attribution on viable /i/ transitions at 10 dB."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_burg_geometry as previous
from scripts import audit_formant_bottlenecks as bottlenecks
from signal_lab.consensus_margins import ROLES, contrast, describe, grids, paired, rank
from signal_lab.formant_assignment import EPS
from signal_lab.formant_bottlenecks import bank_evidence, observations
from signal_lab.formant_costs import TERMS, term_bank
from signal_lab.formant_tradeoffs import reconstruct
from signal_lab.pole_models import FS, prepare

prior = previous.prior
MANIFEST = "6e9bf3f5cca851f7a96235e572f1362adb48bcccd72cf4d20953598b11a17b1f"
PATHS = ("4.5", "D")


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_burg_487.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.7 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def infer(audio):
    times, series = prior.infer(audio)
    base, variant, pools = reconstruct(audio, times, series)
    traces = {"4.5": base, "D": variant}
    picks = {name: np.stack([observations(pool, trace, i) for i, pool in enumerate(pools)])
             for name, trace in traces.items()}
    evidence = bank_evidence(audio, times, pools)
    panel = prepare(audio, FS)
    ranks = {}
    for i, terms in term_bank(audio, panel, pools).items():
        ranks[i] = {}
        for name, (frame, values) in grids(pools[i], terms, panel.magnitude[i]).items():
            ranking = rank(frame, values)
            if not np.array_equal(frame.triples[ranking.local], traces[name].local[i]):
                raise ArithmeticError("Frozen local pick mismatch")
            ranks[i][name] = ranking
    return times, traces, evidence, picks, ranks


def summarize(frames, roles):
    groups = defaultdict(list)
    for row in frames+roles:
        if row["gap"] == "":
            continue
        subsets = ["hits"] if row["local_hit"] else [
            "misses", "rescued" if row["dp_hit"] else "persistent", row["outside"]]
        for subset in subsets:
            groups[row["path"], subset, row.get("role", "joint")].append(row)
    rows = []
    for (name, subset, role), items in sorted(groups.items()):
        by_config = defaultdict(list)
        for r in items:
            by_config[r["config"]].append(r)
        for term in ("gap", *TERMS):
            values = [r[term] for r in items]
            equal = mean(mean(r[term] for r in group) for group in by_config.values())
            rows.append(dict(path=name, subset=subset, role=role, term=term, frames=len(items),
                             configs=len(by_config), mean=mean(values), median=median(values),
                             config_mean=equal, positive=sum(v > EPS for v in values),
                             zero=sum(abs(v) <= EPS for v in values), negative=sum(v < -EPS for v in values),
                             leader=sum(r["leader"] == term for r in items) if term != "gap" else "",
                             ties=sum(r["leader"] == "tie" for r in items),
                             none=sum(r["leader"] == "none" for r in items)))
    return rows


def check_panel(replayed, frames, roles, pairs):
    old = previous.read("formant_bottlenecks_i10_486.csv")
    for actual, expected in zip(replayed, old, strict=True):
        if {k: str(v) for k, v in actual.items()} != expected:
            raise ArithmeticError("4.8.6 frame mismatch")
    focus = previous.read("formant_burg_focus_487.csv")
    cohort = {(int(r["config"]), int(r["frame"])): r["group"] for r in focus}
    if len(cohort) != 288 or len(old) != 576:
        raise ArithmeticError("Incomplete focus")
    for r in replayed:
        group = "viable" if r["feasible"] else ("wide" if r["stable"] else "absent")
        if group != cohort[r["config"], r["frame"]]:
            raise ArithmeticError("4.8.7 cohort mismatch")
    keys = {(r["config"], r["frame"]) for r in pairs}
    if (keys != {k for k, v in cohort.items() if v == "viable"} or len(pairs) != 83
            or len(frames) != 166 or len(roles) != 498):
        raise ArithmeticError("Incorrect number of contrasts")
    for path, hits in zip(PATHS, ((18, 17, 10), (19, 18, 10)), strict=True):
        rows = [r for r in frames if r["path"] == path]
        if tuple(sum(r[k+"_hit"] for r in rows) for k in ("local", "dp", "final")) != hits:
            raise ArithmeticError("Unexpected stage hits")


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    replayed, frames, roles, pairs = [], [], [], []
    for j, (condition, level, audio) in enumerate(prior.stimuli()):
        if condition.vowel != "i" or level != 10:
            continue
        config = j//len(prior.SNR)+1
        times, traces, evidence, picks, ranks = infer(audio)
        ref, regions = condition.reference(times), prior.masks(times)
        current = []
        bottlenecks.collect(defaultdict(Counter), Counter(), current, config, "i", "10",
                            regions, evidence, picks, ref)
        replayed.extend(current)
        comparisons = {}
        for r in current:
            if not r["feasible"]:
                continue
            name, i = r["path"], r["frame"]
            trace, ranking = traces[name], ranks[i][name]
            result = contrast(ranking, ref[i], trace.path[i], trace.final[i])
            comparisons[i, name] = result
            row, detail = describe(ranking, result, ref[i])
            if (result.count != r["n_correct"] or row["outside"] != r["local_outside"]
                    or (result.hit, result.dp_hit, result.final_hit) != (r["local"], r["dp"], r["final"])):
                raise ArithmeticError("Contrast differs from frozen decisions")
            label = dict(path=name, config=config, frame=i)
            frames.append(dict(**label, **row))
            for item in detail:
                roles.append(dict(**label, local_hit=row["local_hit"], dp_hit=row["dp_hit"],
                                  outside=row["outside"], **item))
        for i in sorted({key[0] for key in comparisons}):
            row = paired(ranks[i]["4.5"], ranks[i]["D"], comparisons[i, "4.5"], comparisons[i, "D"])
            pairs.append(dict(config=config, frame=i, **row))
    check_panel(replayed, frames, roles, pairs)
    summary = summarize(frames, roles)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in (("frames", frames), ("roles", roles), ("paired", pairs), ("summary", summary)):
        prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
