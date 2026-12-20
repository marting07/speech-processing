"""4.8.6: track feasibility, selections and recoveries on synthetic speech."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_formant_tradeoffs as tradeoffs
from scripts import benchmark_asymmetric_f2 as frozen
from signal_lab.formant_bottlenecks import (
    FAILURES, SCOPES, bank_evidence, observations, score, supply,
)
from signal_lab.formant_tradeoffs import pattern, reconstruct

prior = frozen.prior
MANIFEST = "d53252f02b3a1691dd071ba6086be80b63f6409e350ecb09f871179bcb529144"
STAGES = ("frames", "periodic", "detected", "stable", "in_range", "admitted", "feasible",
          "local", "dp", "final", "local_misses", "dp_gains", "dp_losses", "smooth_gains",
          "smooth_losses", "final_without_triple", "feasible_final_miss")


def verify():
    frozen.verify()
    manifest = ROOT/"docs/formant_asymmetric_485.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.5 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def infer(audio):
    times, series = prior.infer(audio)
    base, variant, pools = reconstruct(audio, times, series)
    frames = bank_evidence(audio, times, pools)
    picks = {name: np.stack([observations(pool, trace, i) for i, pool in enumerate(pools)])
             for name, trace in (("4.5", base), ("D", variant))}
    return times, series, frames, picks


def collect(groups, absent, focus, config, vowel, snr, regions, frames, picks, reference):
    for part in ("transition", "steady"):
        cuts = list(product(("all", snr), ("all", vowel), ("voiced", part)))
        for i in np.flatnonzero(regions[part]):
            ref = reference[i]
            bank = supply(frames[i], ref)
            if bank.periodic:
                for group in cuts:
                    absent[group+(bank.missing_stable, bank.missing_admitted)] += 1
            for path, values in picks.items():
                decisions = values[i]
                outcomes = score(bank, decisions, ref)
                for role, record in outcomes.items():
                    for group in cuts:
                        groups[(path, *group, role)].update(record)
                if (vowel, snr, part) == ("i", "10", "transition"):
                    row = dict(path=path, config=config, frame=i, periodic=int(bank.periodic),
                               n_stable=len(frames[i].stable), n_admitted=len(frames[i].admitted),
                               n_triples=len(frames[i].triples), n_correct=bank.n_joint,
                               missing_stable=bank.missing_stable if bank.periodic else "not_tested",
                               missing_admitted=bank.missing_admitted if bank.periodic else "not_tested")
                    joint = outcomes["joint"]
                    row.update({k: joint[k] for k in STAGES[2:10]})
                    row["result"] = next((k for k in FAILURES if joint["fail_"+k]), "hit")
                    for j, stage in enumerate(("local", "dp", "final")):
                        row[stage+"_outside"] = pattern(abs(decisions[j]-ref) > 100) if bank.detected else "gap"
                    for k, role in enumerate(("F1", "F2", "F3")):
                        row[role+"_ref"] = ref[k]
                        for j, stage in enumerate(("local", "dp", "final")):
                            row[role+"_"+stage] = decisions[j, k] if bank.detected else ""
                    focus.append(row)


def check_counts(c):
    if (c["local"]+c["local_misses"] != c["feasible"]
            or c["local"]+c["dp_gains"]-c["dp_losses"] != c["dp"]
            or c["dp"]+c["smooth_gains"]-c["smooth_losses"] != c["final"]
            or c["feasible"]-c["feasible_final_miss"]+c["final_without_triple"] != c["final"]
            or c["smooth_losses"] != c["fail_smooth_loss"]
            or sum(c["fail_"+k] for k in FAILURES) != c["frames"]-c["final"]):
        raise ArithmeticError("Unbalanced stage accounting")


def check_controls(groups):
    for table in ("joint", "roles"):
        with (ROOT/f"docs/formant_asymmetric_{table}_485.csv").open(newline="") as stream:
            for r in csv.DictReader(stream):
                if r["policy"] != "shared":
                    continue
                key = (r["path"], r["snr"], r["vowel"], r["region"], r.get("role", "joint"))
                c = groups[key]
                if (c["frames"], c["detected"], c["final"]) != (
                        int(r["frames"]), int(r["detected"]), int(r.get("hits", r.get("joint100")))):
                    raise ArithmeticError(f"4.8.5 control mismatch: {key}")
    with (ROOT/"docs/formant_origins_stages_471.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            role = "F23" if r["role"] == "joint" else r["role"]
            key = ("4.5", r["snr"], r["vowel"], r["region"], role)
            if any(groups[key][k] != int(r[k]) for k in STAGES if k in r):
                raise ArithmeticError(f"4.7.1 control mismatch: {key}")


def tables(groups, absent, focus):
    if (len(groups) != 720 or len(focus) != 576
            or len({(r["path"], r["config"], r["frame"]) for r in focus}) != 576):
        raise ArithmeticError("Incomplete stage panel")
    stages, failures = [], []
    for (path, snr, vowel, region, role), c in sorted(groups.items()):
        check_counts(c)
        n = (240 if vowel == "all" else 48)*(3 if snr == "all" else 1)
        if n*dict(transition=6, steady=14, voiced=20)[region] != c["frames"]:
            raise ArithmeticError("Incomplete stratum")
        label = dict(path=path, snr=snr, vowel=vowel, region=region, role=role)
        stages.append(dict(**label, **{k: c[k] for k in STAGES}))
        failures.append(dict(**label, failed=c["frames"]-c["final"],
                             **{k: c["fail_"+k] for k in FAILURES}))
    missing = [dict(snr=s, vowel=v, region=r, missing_stable=a, missing_admitted=b, frames=n)
               for (s, v, r, a, b), n in sorted(absent.items())]
    return dict(stages=stages, failures=failures, missing=missing, i10=focus)


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups, absent, focus = defaultdict(Counter), Counter(), []
    controls = defaultdict(prior.Totals), defaultdict(Counter), Counter()
    expected = product(prior.conditions(), prior.SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(prior.stimuli(), expected, strict=True)):
        if key != (condition, level):
            raise ArithmeticError("Unexpected stimulus order")
        times, series, frames, picks = infer(audio)
        reference, regions = condition.reference(times), prior.masks(times)
        snr = str(level or "clean")
        prior.collect(*controls, condition, snr, regions, reference, series)
        collect(groups, absent, focus, i//len(prior.SNR)+1, condition.vowel, snr,
                regions, frames, picks, reference)
        if (i+1) % 120 == 0:
            print(f"Processed {i+1} stimuli", flush=True)
    tradeoffs.validate_previous(*controls)
    check_controls(groups)
    result = tables(groups, absent, focus)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in result.items():
        prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
