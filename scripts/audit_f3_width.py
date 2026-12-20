"""4.9.2: bidirectional width-only intervention on common detections in group 00."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_regressions as previous
from signal_lab.f3_regressions import compare, describe, reconstruct
from signal_lab.f3_width import MODES, STAGES, exchange, score

benchmark = previous.previous
prior = previous.prior
MANIFEST = "7ffb04d14de4df1030e18d5293d5c5f8f5a94d7d61e93a35c6f26c64b36f5020"
SIZES = {"LPC-B": 1456, "LPC-C": 1445}


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_regressions_491.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.9.1 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def protect(trace, history):
    for obj in (trace, history):
        for field in vars(obj).values():
            if isinstance(field, np.ndarray):
                field.flags.writeable = False


def evaluate(task):
    config, condition, source, _ = task
    old, cases = [], []
    for draw in benchmark.DRAWS:
        seed = benchmark.noise_seed(config, draw)
        waves, _ = benchmark.paired_mix(source, seed)
        times, banks, _ = benchmark.infer(waves["weak"])
        ref = condition.reference(times)
        indices = np.flatnonzero(prior.masks(times)["transition"]).tolist()
        for selector in benchmark.SELECTORS:
            traces = {k: banks[k].paths[selector] for k in previous.NAMES}
            histories = {k: reconstruct(t, banks[k].pools) for k, t in traces.items()}
            for k, trace in traces.items():
                protect(trace, histories[k])
            for i in indices:
                target = float(ref[i, 2])
                label = dict(config=config, draw=draw, seed=seed, frame=i, selector=selector)
                obs = {k: describe(t, banks[k].pools, histories[k], i, target)
                       for k, t in traces.items()}
                for name in previous.VARIANTS:
                    pair = compare(obs["Burg"], obs[name])
                    old.append(dict(**label, bank=name, target_hz=target, **pair))
                    if pair["group"] != "00" or not (pair["base_detected"] and pair["new_detected"]):
                        continue
                    for recipient, donor in ((name, "Burg"), ("Burg", name)):
                        trials = exchange(traces[recipient], histories[recipient], histories[donor], i)
                        for trial in trials:
                            result = score(trial, target)
                            for stage in STAGES:
                                if result["own_"+stage+"_hit"] != obs[recipient][stage]:
                                    raise ArithmeticError("Changed own-width classification")
                            cases.append(dict(**label, bank=name, receiver=recipient, donor=donor,
                                              event=pair["event"], **result))
    return old, cases


def replay(rows):
    for name, records in previous.summarize(rows).items():
        old = previous.read(f"formant_regressions_{name}_491.csv")
        for current, frozen in zip(records, old, strict=True):
            if {k: str(v) for k, v in current.items()} != frozen:
                raise ArithmeticError(f"4.9.1 mismatch: {name}")


def validate(rows):
    counts = Counter()
    keys = set()
    for r in rows:
        bank = r["bank"]
        if {r["receiver"], r["donor"]} != {"Burg", bank}:
            raise ArithmeticError("Incorrect donor")
        group = (r["selector"], bank, r["receiver"], r["mode"])
        counts[group] += 1
        keys.add((*group, r["config"], r["draw"], r["frame"]))
    expected = {(s, b, side, m): n for b, n in SIZES.items() for s in benchmark.SELECTORS
                for side in (b, "Burg") for m in MODES}
    if counts != expected or len(keys) != len(rows):
        raise ArithmeticError("Incomplete or duplicated paired design")


def stage_metrics(items, stage):
    before = [r["own_"+stage+"_error"] for r in items]
    after = [r["trial_"+stage+"_error"] for r in items]
    delta = [b-a for a, b in zip(before, after, strict=True)]
    hits = [(r["own_"+stage+"_hit"], r["trial_"+stage+"_hit"]) for r in items]
    gain, loss = hits.count((0, 1)), hits.count((1, 0))
    return dict(n=len(items), own_hits=sum(a for a, _ in hits), trial_hits=sum(b for _, b in hits),
                gain=gain, loss=loss, net=gain-loss, own_mae=mean(before), trial_mae=mean(after),
                mean_delta=mean(delta), median_delta=median(delta),
                closer=sum(d < -1e-8 for d in delta), farther=sum(d > 1e-8 for d in delta))


def flow(items, side):
    hits = [tuple(r[side+"_"+s+"_hit"] for s in STAGES) for r in items]
    totals = dict(from_dp=sum(a for a, _, _ in hits),
                  back_gain=sum(b > a for a, b, _ in hits),
                  back_loss=sum(b < a for a, b, _ in hits),
                  guard_gain=sum(c > b for _, b, c in hits),
                  guard_loss=sum(c < b for _, b, c in hits),
                  guards=sum(r[side+"_guard"] for r in items),
                  final=sum(c for _, _, c in hits))
    if (totals["from_dp"]+totals["back_gain"]-totals["back_loss"]
            +totals["guard_gain"]-totals["guard_loss"] != totals["final"]):
        raise ArithmeticError("Unbalanced filter stages")
    return totals


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for factor in ("all", "event", "config", "draw", "frame"):
            groups[r["selector"], r["bank"], r["receiver"], r["mode"],
                   factor, r.get(factor, "all")].append(r)
    summary, flows = [], []
    for (selector, bank, receiver, mode, factor, value), items in groups.items():
        label = dict(selector=selector, bank=bank, receiver=receiver, mode=mode,
                     factor=factor, value=value)
        stages = STAGES if factor in ("all", "event") else ("final",)
        for stage in stages:
            summary.append(dict(**label, stage=stage, **stage_metrics(items, stage)))
        if factor == "all":
            for side in ("own", "trial"):
                flows.append(dict(**label, side=side, n=len(items), **flow(items, side),
                                  changed_r=sum(r["changed_r"] > 0 for r in items),
                                  changed_initial=sum(r["changed_initial"] for r in items),
                                  lower_changed=sum(r["lower_changed"] for r in items)))
    return dict(frames=rows, summary=summary, flows=flows)


def run(output, workers=4):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    tasks = [t for t in benchmark.previous.baseline.panel() if t[1].entry_db == 0]
    old, rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for controls, cases in pool.map(evaluate, tasks):
            old.extend(controls)
            rows.extend(cases)
    replay(old)
    validate(rows)
    tables = summarize(rows)
    verify()
    output.mkdir(mode=0o700)
    for name, records in tables.items():
        prior.write_csv(output/f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
