"""4.10.3: replay the frozen synthetic panel and save all eight F3 substitutions."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_f3_kalman as frozen
from signal_lab.f3_temporal import MASKS, STAGES, replay

MANIFEST = "e2e80d82ded3ed9d60dfa938ab2392157d12e153aa39f061d2c8e47cec32d918"
DOCS = ROOT/"docs"
KEY = (*frozen.FIELDS, "onset", "length")
VALUES = tuple(f"{stage}_{m}" for m in MASKS for stage in (*STAGES, "fallback"))


def verify():
    frozen.verify()
    digest = frozen.benchmark.baseline.prior.digest
    manifest = DOCS/"formant_kalman_4102.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.10.2 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def substitutions(models, audits, selector, center, bank):
    audit = audits[bank]
    start, stop = audit.extent[center]
    if start < 0:
        return None
    idx = slice(start, stop)
    b, e = (audits[k].history.bw[idx, 2] for k in frozen.BANKS)
    hz = models[bank].paths[selector].measured[idx]
    values, fallback = replay(hz, audit.history.bw[idx], b, e, center-start)
    own = 0 if bank == "Burg" else 7
    if (values[own, 2] != audit.common[center] or
            values[7-own, 2] != audit.swapped[center]):
        raise ArithmeticError("4.10.2 common interval endpoints changed")
    return values, fallback


def evaluate(task):
    config, condition, source, _ = task
    split = frozen.benchmark.zoom.panel.split(condition)
    rows = []
    for draw, seed, level, step, wave in frozen.benchmark.signals(config, source):
        times, models = frozen.infer(wave)
        audits = {s: frozen.paired(models, s) for s in frozen.benchmark.SELECTORS}
        for i in frozen.CENTERS:
            for selector, pair in audits.items():
                for bank in frozen.BANKS:
                    trial = substitutions(models, pair, selector, i, bank)
                    target = condition.reference(times)[i, 2]
                    obs = frozen.observation(models[bank], selector, pair[bank], i, target)
                    key = (config, split, draw, seed, level, step, i, selector, bank,
                           condition.onset, condition.length_ratio)
                    payload = ()
                    if trial is not None:
                        values, fallback = trial
                        payload = tuple(np.column_stack((values-target, fallback)).ravel())
                    rows.append((key, obs, payload))
    return rows


def validate(row, archive):
    key, obs, payload = row
    if (archive is None or tuple(str(x) for x in key) != tuple(archive[k] for k in KEY)
            or any(str(v) != archive[k] for k, v in obs.items())
            or len(obs)+len(KEY) != len(archive)
            or len(payload) != (len(VALUES) if archive["common_error"] else 0)):
        raise ArithmeticError(f"Frozen 4.10.2 mismatch at {key}")


def run(output, workers):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    tasks = [t for t in frozen.benchmark.baseline.previous.baseline.panel() if t[1].entry_db == 0]
    frozen.benchmark.zoom.panel.check_panel(tasks)
    output.mkdir(mode=0o700)
    total = shared = 0
    with (DOCS/"formant_kalman_frames_4102.csv").open(newline="") as archive, (
            output/"frames.csv").open("x", newline="") as stream, ProcessPoolExecutor(workers) as pool:
        expected = csv.DictReader(archive)
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow((*KEY, *VALUES))
        for j, rows in enumerate(pool.map(evaluate, tasks), 1):
            for row in rows:
                validate(row, next(expected, None))
                key, _, payload = row
                total += 1
                if payload:
                    writer.writerow((*key, *payload))
                    shared += 1
            print(f"{j}/{len(tasks)} configurations", flush=True)
        if next(expected, None) is not None or total != 70272:
            raise ArithmeticError("Incomplete 4.10.2 replay")
    verify()
    print(f"{total} matched, {shared} shared rows, {shared*8} receiver-mask observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
