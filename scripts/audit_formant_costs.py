"""Read-only development audit of the stepwise 4.5.2 loss margins."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_formant_context import verify as verify_context
from scripts.benchmark_formant_tracking import development, write_csv
from scripts.validate_uno_b import inputs, verified
from signal_lab.formant_assignment import contained, replay
from signal_lab.formant_context import analyze, paths
from signal_lab.formant_costs import TERMS, acoustic, compare, region, term_bank

MANIFEST = "804d7ef11107edcd47a445017b253ff3715d4475824752db47465a6fcede5be3"
READINGS = "468e05cf251b194cb601e8d98862347ad02b141833e825f509c6adedc9917213"


def verify(root=ROOT):
    verify_context(root)
    raw = (root/"docs/formant_context_452.sha256").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Changed 4.5.2 manifest")
    for line in raw.decode().splitlines():
        expected, name = line.split("  ")
        if sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed frozen file: {name}")


def panel(root):
    source = root/"private_vowels_431"
    data = list(development(source))
    folder = root/"private_uno_434/secondary"
    if sha256((folder/"lock.json").read_bytes()).hexdigest() != READINGS:
        raise ValueError("Changed 4.3.4 readings")
    uno, _, _ = inputs(source)
    marks = verified(folder, uno)["zoom"]
    # The two panels have different permutations. Join only identical PCM.
    lookup = {x.tobytes(): m for (_, x), m in zip(uno, marks, strict=True)}
    if len(lookup) != len(uno) or not lookup.keys() <= {x.tobytes() for x, _ in data}:
        raise ValueError("Unmatched secondary readings")
    for x, ref in data:
        if ref is not None and None not in ref.hz[1:]:
            yield x, ref, lookup.get(x.tobytes(), {})


def measure(dataset, schedule):
    for audio, ref, marks in dataset:
        fit, pools, full = replay(audio)
        group, sweeps = next((g, s) for r, g, s in analyze(fit, pools, full, ref)
                             if r == "joint")
        if group not in ("control", "lost"):
            continue
        core = np.flatnonzero(contained(fit.times, ref))
        start, stop = core[0], core[-1]+1
        windows = paths(pools, full, start, stop)
        bank = term_bank(audio, fit, pools)
        for direction, step in schedule:
            if group == "lost" and sweeps[direction][1]["loss"] != step:
                continue
            points = windows[direction]
            if step >= len(points):
                continue
            prev, cur = points[step-1:step+1]
            totals, roles, trace = compare(pools, bank, start, prev, cur)
            label = (direction, step, group)
            yield "margins", label, dict(**totals, left_added=int(cur.left > prev.left),
                right_added=int(cur.right > prev.right),
                changed=int(not np.array_equal(prev.picks, cur.picks)))
            for k, row in enumerate(roles, 1):
                yield "roles", (*label, k), row
            for side, distance, local, edge, base, base_edges, free_hz, fixed_hz in trace:
                for k in range(3):
                    row = dict(zip(TERMS, local[k], strict=True))
                    row.update(local_delta=local[k].sum(), edge_delta=edge[k],
                               free_local=base[k].sum(), free_edge=base_edges[k],
                               free_jump_hz=free_hz[k], fixed_jump_hz=fixed_hz[k])
                    yield "trace", (*label, side, distance, k+1), row
                if direction == "right":
                    i = stop+distance-1
                    tv, db = acoustic(fit.magnitude[i-1:i+1])
                    source, target = [region(t*1000, marks) for t in fit.times[i-1:i+1]]
                    first = region(fit.times[stop-1]*1000, marks)
                    yield "acoustic", (*label, distance), dict(tv=tv, db=db, marked=int(bool(marks)),
                        marked_pair=int(bool(source and target)),
                        u_to_n=int((source, target) == ("u", "n")),
                        core_u_to_n=int((first, target) == ("u", "n")),
                        u=int(target == "u"), n=int(target == "n"), o=int(target == "o"))


def aggregate(records, schedule, controls):
    buckets = defaultdict(lambda: defaultdict(list))
    for table, key, row in records:
        buckets[table][key].append(row)
    for key, expected in schedule.items():
        rows = buckets["margins"][(*key, "lost")]
        if len(rows) != int(expected["nuclei"]):
            raise ValueError("Missing 4.5.2 losses")
        for name in ("local_inside", "inner", "left_cross", "right_cross",
                     "local_outside", "outer_edges", "gap"):
            if round(float(np.mean([r[name] for r in rows])), 6) != float(expected[name]):
                raise ArithmeticError(f"Failed to reconstruct 4.5.2: {name}")
        matched = buckets["margins"][(*key, "control")]
        if len(matched) != int(controls[key]["nuclei"]) or any(
                sum(r[k] for r in matched) != int(controls[key][k])
                for k in ("left_added", "right_added")):
            raise ValueError("Control coverage differs from 4.5.2")
    labels = dict(margins=(), roles=("formant",), trace=("side", "distance", "formant"),
                  acoustic=("distance",))
    counts = {"left_added", "right_added", "changed", "u", "n", "o", "u_to_n",
              "core_u_to_n", "marked_pair", "marked"}
    for table, extra in labels.items():
        output = []
        for key, rows in sorted(buckets[table].items()):
            names = ("direction", "step", "group", *extra)
            row = dict(zip(names, key, strict=True), nuclei=len(rows))
            for field in rows[0]:
                values = [r[field] for r in rows]
                if field in counts:
                    row[field] = sum(values)
                else:
                    row[field] = round(float(np.mean(values)), 6)
                    if table == "acoustic":
                        row[field+"_min"] = round(float(min(values)), 6)
                        row[field+"_max"] = round(float(max(values)), 6)
            output.append(row)
        yield table, output


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    with (ROOT/"docs/formant_context_margins_452.csv").open(newline="") as stream:
        schedule = {(r["direction"], int(r["step"])): r for r in csv.DictReader(stream)}
    with (ROOT/"docs/formant_context_curves_452.csv").open(newline="") as stream:
        controls = {(r["direction"], int(r["step"])): r for r in csv.DictReader(stream)
                    if r["role"] == "joint" and r["group"] == "control"}
    results = list(aggregate(measure(panel(ROOT/"trained_models"), schedule), schedule, controls))
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results:
        write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
