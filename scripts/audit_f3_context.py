"""4.9.3: temporal F3 uncertainty and preservation of correct DP measurements."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_width as width
from signal_lab.f3_context import TRIALS, isolate
from signal_lab.f3_regressions import compare, describe, reconstruct
from signal_lab.f3_width import STAGES, score

benchmark = width.benchmark
previous = width.previous
MANIFEST = "39b961a0c0b2bed5576d1c30d14420f9bedc155cdcb06c3ccafa45a2add73ee5"


def verify():
    width.verify()
    manifest = ROOT/"docs/formant_width_492.sha256"
    if width.prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.9.2 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if width.prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def cohort(pair):
    if not (pair["base_detected"] and pair["new_detected"]):
        return "excluded"
    if pair["new_dp"]:
        return "dp_hit"
    return "00" if pair["group"] == "00" else "other_miss"


def record(label, target, pair, pieces, controls):
    ref = controls["shared"]
    row = dict(**label, target_hz=target, cohort=cohort(pair), group=pair["group"])
    for k in ("start", "stop", "shared_start", "shared_stop", "dp", "own_r", "trial_r",
              "own_forward", "own_backward", "own_final", "own_guard"):
        row[k] = ref[k]
    for mode, trial in {**pieces, **controls}.items():
        row[mode+"_changes"] = trial["changed_r"]
        row[mode+"_guard"] = trial["trial_guard"]
        for stage in STAGES:
            row[mode+"_"+stage] = trial["trial_"+stage]
    return row


def evaluate(task):
    config, condition, source, _ = task
    if condition.vowel != "i" or condition.entry_db != 0:
        raise ValueError("Unexpected source")
    old, controls, rows = [], [], []
    for draw in benchmark.DRAWS:
        seed = benchmark.noise_seed(config, draw)
        waves, _ = benchmark.paired_mix(source, seed)
        times, banks, _ = benchmark.infer(waves["weak"])
        indices = np.flatnonzero(width.prior.masks(times)["transition"]).tolist()
        if indices != list(range(8, 14)):
            raise ArithmeticError("Unexpected grid")
        ref = condition.reference(times)
        for selector in benchmark.SELECTORS:
            traces = {k: banks[k].paths[selector] for k in previous.NAMES}
            histories = {k: reconstruct(t, banks[k].pools) for k, t in traces.items()}
            for k, trace in traces.items():
                width.protect(trace, histories[k])
            for i in indices:
                target = float(ref[i, 2])
                obs = {k: describe(t, banks[k].pools, histories[k], i, target)
                       for k, t in traces.items()}
                for bank in previous.VARIANTS:
                    label = dict(config=config, draw=draw, seed=seed, frame=i,
                                 selector=selector, bank=bank)
                    pair = compare(obs["Burg"], obs[bank])
                    old.append(dict(**label, target_hz=target, **pair))
                    if cohort(pair) == "excluded":
                        continue
                    pieces, joint = isolate(traces[bank], histories[bank], histories["Burg"], i)
                    rows.append(record(label, target, pair, pieces, joint))
                    if pair["group"] == "00":
                        for trial in joint.values():
                            controls.append(dict(**label, receiver=bank, donor="Burg",
                                                 event=pair["event"], **score(trial, target)))
    return old, controls, rows


def validate(old, controls, rows):
    width.replay(old)
    reference = (r for r in previous.read("formant_width_frames_492.csv") if r["donor"] == "Burg")
    for trial, frozen in zip(controls, reference, strict=True):
        if {k: str(v) for k, v in trial.items()} != frozen:
            raise ArithmeticError("4.9.2 mismatch")
    common = (r for r in old if cohort(r) != "excluded")
    for r, orig in zip(rows, common, strict=True):
        if any(r[k] != orig[k] for k in ("selector", "bank", "config", "draw", "frame", "target_hz")):
            raise ArithmeticError("Changed membership")
        if r["cohort"] != cohort(orig) or r["dp"] != orig["new_dp_hz"]:
            raise ArithmeticError("Changed DP")
        for stage in STAGES:
            if r["own_"+stage] != orig["new_"+stage+"_hz"]:
                raise ArithmeticError("Changed smoother")


def measure(items, mode, stage):
    errors = np.array([[abs(r[side+"_"+stage]-r["target_hz"]) for side in ("own", mode)]
                       for r in items])
    if not np.isfinite(errors).all():
        raise ArithmeticError("Nonfinite error")
    a, b = errors.T
    own, trial = a <= 100, b <= 100
    active = np.array([r[mode+"_changes"] > 0 for r in items])
    if np.any(a[~active] != b[~active]):
        raise ArithmeticError("Inactive intervention changed error")
    change = b-a
    return dict(n=len(items), active=int(active.sum()), own_hits=int(own.sum()),
                trial_hits=int(trial.sum()), gain=int((trial & ~own).sum()),
                loss=int((own & ~trial).sum()), net=int(trial.sum()-own.sum()),
                own_mae=float(a.mean()), trial_mae=float(b.mean()),
                mean_delta=float(change.mean()), median_delta=float(np.median(change)),
                own_guards=sum(r["own_guard"] for r in items),
                trial_guards=sum(r[mode+"_guard"] for r in items))


def summarize(old, rows):
    groups, original = defaultdict(list), defaultdict(list)
    for r in old:
        original[r["selector"], r["bank"]].append(r)
    for r in rows:
        for factor, value in (("all", "all"), ("cohort", r["cohort"]),
                              ("config", r["config"]), ("draw", r["draw"])):
            groups[r["selector"], r["bank"], factor, value].append(r)
    summary, panel = [], []
    for (selector, bank, factor, value), items in groups.items():
        for mode in TRIALS:
            label = dict(selector=selector, bank=bank, mode=mode)
            for stage in STAGES if factor in ("all", "cohort") else ("final",):
                metrics = measure(items, mode, stage)
                summary.append(dict(**label, factor=factor, value=value, stage=stage, **metrics))
            if factor != "all":
                continue
            full = original[selector, bank]
            excluded = [r for r in full if cohort(r) == "excluded"]
            kept = sum(r["new_final"] for r in excluded)
            hits = sum(r["new_final"] for r in full)
            if len(full) != 2880 or len(items)+len(excluded) != len(full) or hits != metrics["own_hits"]+kept:
                raise ArithmeticError("Unbalanced panel")
            panel.append(dict(**label, n=len(full), common=len(items), untouched=len(excluded),
                              untouched_hits=kept, own_hits=hits, trial_hits=metrics["trial_hits"]+kept,
                              gain=metrics["gain"], loss=metrics["loss"], net=metrics["net"]))
    return dict(frames=rows, summary=summary, panel=panel)


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in benchmark.previous.baseline.panel() if t[1].entry_db == 0]
    old, controls, rows = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for original, joint, cases in pool.map(evaluate, tasks):
            old.extend(original)
            controls.extend(joint)
            rows.extend(cases)
    validate(old, controls, rows)
    tables = summarize(old, rows)
    verify()
    output.mkdir(mode=0o700)
    for name, records in tables.items():
        width.prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
