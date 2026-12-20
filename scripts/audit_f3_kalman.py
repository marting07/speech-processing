"""4.10.2: replay Burg and LPC-E and validate against both frozen archives."""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_transitions as previous
from signal_lab.f3_kalman import BANKS, CENTERS, infer, observation, paired

benchmark = previous.previous
MANIFEST = "c674e9c15db2af6f5e8f1e2bb40dfdb36c9e3aba312e07c84ed599105792ee7a"
FIELDS = ("config", "split", "draw", "seed", "level", "step", "frame", "selector", "bank")


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_transitions_4101.sha256"
    digest = benchmark.baseline.prior.digest
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.10.1 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def evaluate(task):
    config, condition, source, _ = task
    split = benchmark.zoom.panel.split(condition)
    rows = []
    for draw, seed, level, step, wave in benchmark.signals(config, source):
        times, models = infer(wave)
        if list(np.flatnonzero(benchmark.baseline.prior.masks(times)["transition"])) != list(CENTERS):
            raise ArithmeticError("Different transition grid")
        if any(model.unresolved for model in models.values()):
            raise ArithmeticError("Unexpected unresolved polynomial")
        audits = {s: paired(models, s) for s in benchmark.SELECTORS}
        ref = condition.reference(times)
        for i in CENTERS:
            for selector, paths in audits.items():
                for bank, model in models.items():
                    label = dict(config=config, split=split, draw=draw, seed=seed, level=level,
                                 step=step, frame=i, selector=selector, bank=bank)
                    record = observation(model, selector, paths[bank], i, ref[i, 2])
                    scores = benchmark.baseline.score(model, selector, i, ref[i])
                    final = model.paths[selector].final[i]
                    errors = abs(final-ref[i]) if scores["detected"] else ("",)*3
                    check = tuple(str(scores[k]) for k in benchmark.METRICS)+tuple(map(str, errors))
                    rows.append((dict(**label, onset=condition.onset, length=condition.length_ratio,
                                      **record), check))
    return rows


def validate(rows, archive, histories):
    for r, actual in rows:
        old = next(archive, None)
        if (not old or any(old[k] != str(r[k]) for k in FIELDS)
                or actual != tuple(old[k] for k in benchmark.FIELDS)):
            raise ArithmeticError("4.10 observation mismatch")
        for name, metric in zip(("detected", "available", "local", "dp", "final"),
                                ("detected", "available", "local_f3", "dp_f3", "final_f3"), strict=True):
            if r[name] != int(old[metric]):
                raise ArithmeticError("Replayed hit mismatch")
        if r["detected"] and abs(r["final_error"]) != float(old["error_f3"]):
            raise ArithmeticError("Signed F3 error mismatch")
    if len(rows) != 122*len(CENTERS)*2*2:
        raise ArithmeticError("Missing configuration rows")
    for (b, _), (e, _) in zip(rows[::2], rows[1::2], strict=True):
        if (b["bank"], e["bank"]) != BANKS or any(b[k] != e[k] for k in FIELDS[:-1]):
            raise ArithmeticError("Misaligned banks")
        key = tuple(str(b[k]) for k in ("split", "onset", "level", "step", "selector"))
        codes = tuple("p"+"".join(str(r[k]) for k in ("available", "local", "dp", "final"))
                      for r in (b, e))
        histories[key+codes] += 1


def run(output, workers):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    tasks = [t for t in benchmark.baseline.previous.baseline.panel() if t[1].entry_db == 0]
    benchmark.zoom.panel.check_panel(tasks)
    expected = (r for r in previous.read("frames") if r["bank"] in BANKS)
    counts = Counter()
    output.mkdir(mode=0o700)
    with (output/"frames.csv").open("x", newline="") as stream, ProcessPoolExecutor(workers) as pool:
        for j, rows in enumerate(pool.map(evaluate, tasks), 1):
            validate(rows, expected, counts)
            if j == 1:
                writer = csv.DictWriter(stream, fieldnames=rows[0][0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(r for r, _ in rows)
            print(f"{j}/{len(tasks)} configurations", flush=True)
    if next(expected, None) is not None or counts.total() != 35136:
        raise ArithmeticError("Incomplete panel")
    with (ROOT/"docs/formant_transitions_paths_4101.csv").open(newline="") as stream:
        original = {tuple(r[k] for k in ("split", "onset", "level", "step", "selector",
                                          "burg", "variant")): int(r["n"])
                    for r in csv.DictReader(stream) if r["bank"] == "LPC-E"}
    if counts != original:
        raise ArithmeticError("4.10.1 path mismatch")
    verify()
    print(f"{counts.total()*2} rows, {len(counts)} exact path groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
