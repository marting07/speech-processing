"""4.8.9: F3 competition in the frozen viable /i/ cohort."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_consensus_margins as previous
from signal_lab.consensus_margins import contrast, describe, paired
from signal_lab.f3_competition import measure
from signal_lab.formant_assignment import EPS
from signal_lab.formant_costs import TERMS, check
from signal_lab.formant_energy import spectra

prior = previous.prior
MANIFEST = "4e143980981ee387af73e49f52554fcd7fc1e694b5abe326088daf6eceda2868"
METRICS = ("bw", "hz", "contrast_db", "clean_contrast", "noise_contrast", "support_db",
           "local_snr_db", "vote", "backing", "same_order", "any_order")


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_margins_488.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.8 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def verify_replay(frames, roles, pairs):
    tables = dict(frames=frames, roles=roles, paired=pairs, summary=previous.summarize(frames, roles))
    for name, rows in tables.items():
        old = previous.previous.read(f"formant_margins_{name}_488.csv")
        for row, expected in zip(rows, old, strict=True):
            if {k: str(v) for k, v in row.items()} != expected:
                raise ArithmeticError(f"4.8.8 mismatch: {name}")


def infer(clean, mixture):
    times, traces, evidence, picks, ranks = previous.infer(mixture)
    clean_spectrum, noisy_spectrum = spectra(clean)[1], spectra(mixture)[1]
    pools = [ranks[i]["4.5"].frame if i in ranks else None for i in range(len(times))]
    return times, traces, evidence, picks, ranks, pools, clean_spectrum, noisy_spectrum


def score(config, condition, data, replay, cases):
    times, traces, evidence, picks, ranks, pools, clean, mixture = data
    frames, roles, pairs, replayed = replay
    ref, regions = condition.reference(times), prior.masks(times)
    current = []
    previous.bottlenecks.collect(defaultdict(Counter), Counter(), current, config, "i", "10",
                                 regions, evidence, picks, ref)
    replayed.extend(current)
    comparisons = {}
    for record in current:
        if not record["feasible"]:
            continue
        i, name = record["frame"], record["path"]
        trace, ranking = traces[name], ranks[i][name]
        result = contrast(ranking, ref[i], trace.path[i], trace.final[i])
        comparisons[i, name] = result
        row, detail = describe(ranking, result, ref[i])
        label = dict(path=name, config=config, frame=i)
        frames.append(dict(**label, **row))
        for item in detail:
            roles.append(dict(**label, local_hit=row["local_hit"], dp_hit=row["dp_hit"],
                              outside=row["outside"], **item))
        obs = measure(name, ranking, result, ref[i], pools, regions["transition"], i,
                      clean[i], mixture[i])
        if obs is not None:
            check(obs["f3_gap"], detail[2]["gap"])
            check(obs["joint_gap"], row["gap"])
            cases.append(dict(**label, **obs))
    for i in sorted({key[0] for key in comparisons}):
        row = paired(ranks[i]["4.5"], ranks[i]["D"], comparisons[i, "4.5"], comparisons[i, "D"])
        pairs.append(dict(config=config, frame=i, **row))


def same_pairs(cases):
    """Compare identical ordered C/I pole pairs, not just identical frame keys."""
    by_key = defaultdict(dict)
    for r in cases:
        by_key[r["config"], r["frame"], r["c_pole"], r["i_pole"]][r["path"]] = r
    rows = []
    for (config, i, c, w), paths in by_key.items():
        if len(paths) != 2:
            continue
        a, b = paths["4.5"], paths["D"]
        for prefix in ("c_", "i_"):
            for metric in (*METRICS, "order"):
                if metric not in ("vote", "backing"):
                    check(a[prefix+metric], b[prefix+metric])
        terms = {t: b["cost_"+t]-a["cost_"+t] for t in TERMS}
        check(sum(terms.values()), b["f3_gap"]-a["f3_gap"])
        rows.append(dict(config=config, frame=i, c_pole=c, i_pole=w, base=a["group"], d=b["group"],
                         base_gap=a["f3_gap"], d_gap=b["f3_gap"], **terms))
    return rows


def subsets(cases):
    groups = defaultdict(list)
    for row in cases:
        path = row["path"]
        groups[path, row["group"]].append(row)
        if row["group"] != "control":
            groups[path, "errors"].append(row)
            groups[path, "narrower" if row["i_bw"] < row["c_bw"] else "not_narrower"].append(row)
            if row["group"] != "reassigned":
                groups[path, "non_reassigned"].append(row)
    return groups


def summarize(cases):
    counts, metrics = [], []
    for (path, group), rows in sorted(subsets(cases).items()):
        label = dict(path=path, group=group, frames=len(rows), configs=len({r["config"] for r in rows}))
        summary = dict(**label, i_cheaper=sum(r["f3_gap"] > EPS for r in rows),
                       c_cheaper=sum(r["f3_gap"] < -EPS for r in rows),
                       tied=sum(abs(r["f3_gap"]) <= EPS for r in rows),
                       i_narrower=sum(r["i_bw"] < r["c_bw"] for r in rows),
                       compatible=sum(r["replacements"] > 0 for r in rows),
                       compatible_cheaper=sum(r["replacements"] > 0 and
                                              r["replacement_gap"] < -EPS for r in rows),
                       matched_f2=sum(r["f2_match"] for r in rows),
                       overlap=sum(r["shared_bins"] > 0 for r in rows),
                       dp_hits=sum(r["dp_hit"] for r in rows), final_hits=sum(r["final_hit"] for r in rows))
        for p in ("c_", "i_"):
            for k in ("neighbors", "same_order", "any_order"):
                summary[p+k] = sum(r[p+k] for r in rows)
            summary[p+"noise_dominant"] = sum(r[p+"local_snr_db"] < 0 for r in rows)
        for k in ("f3_gap", "lower_gap", "joint_gap", *("cost_"+t for t in TERMS)):
            summary[k] = mean(r[k] for r in rows)
        for t in (*TERMS, "tie", "none"):
            summary["leader_"+t] = sum(r["leader"] == t for r in rows)
        counts.append(summary)
        for k in (*METRICS, "clean_power", "noise_power"):
            def values(prefix):
                return [float(10*np.log10(r[prefix+k])) if k.endswith("_power")
                        else float(r[prefix+k]) for r in rows]
            c, w = values("c_"), values("i_")
            diff = [x-y for x, y in zip(c, w, strict=True)]
            configs = defaultdict(list)
            for row, value in zip(rows, diff, strict=True):
                configs[row["config"]].append(value)
            metrics.append(dict(**label, metric=k, c_median=median(c), i_median=median(w),
                                mean_delta=mean(diff), median_delta=median(diff),
                                config_delta=mean(mean(v) for v in configs.values()),
                                c_greater=sum(v > EPS for v in diff), i_greater=sum(v < -EPS for v in diff),
                                ties=sum(abs(v) <= EPS for v in diff)))
    return counts, metrics


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    replay = [], [], [], []
    cases = []
    clean = None
    for j, (condition, level, audio) in enumerate(prior.stimuli()):
        if condition.vowel != "i":
            continue
        if level is None:
            clean = condition, audio
        elif level == 10:
            if clean is None or clean[0] != condition:
                raise ValueError("Missing paired clean signal")
            config = j//len(prior.SNR)+1
            data = infer(clean[1], audio)
            score(config, condition, data, replay, cases)
            clean = None
    frames, roles, pairs, replayed = replay
    previous.check_panel(replayed, frames, roles, pairs)
    verify_replay(frames, roles, pairs)
    groups = subsets(cases)
    for path, n, shifted in (("4.5", 52, 11), ("D", 51, 9)):
        if len(groups[path, "errors"]) != n or len(groups[path, "reassigned"]) != shifted:
            raise ArithmeticError("Inconsistent F3 cohort")
    counts, metrics = summarize(cases)
    shared = same_pairs(cases)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in (("cases", cases), ("counts", counts), ("metrics", metrics), ("shared", shared)):
        prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
