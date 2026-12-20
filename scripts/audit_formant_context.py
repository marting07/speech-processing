"""Reproduce the development-only context sweeps of stage 4.5.2."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_formant_assignment import verify as verify_tracking
from scripts.benchmark_formant_tracking import development, write_csv
from signal_lab.formant_assignment import replay
from signal_lab.formant_context import analyze

MANIFEST = "1806f8eebd6595c370f819fc295bb81ab1c1006ef217786eb647eb1d1aec3919"


def verify(root=ROOT):
    verify_tracking(root)
    raw = (root/"docs/formant_assignment_451.sha256").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Changed 4.5.1 manifest")
    for line in raw.decode().splitlines():
        expected, name = line.split("  ")
        if sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed frozen file: {name}")


def aggregate(results):
    counts = Counter()
    batches = defaultdict(list)
    patterns = Counter()
    for name, group, measurements in results:
        counts[name, group] += 1
        if name == "joint" and measurements:
            pattern = tuple(measurements[d][1]["loss"] or 0 for d in ("left", "right", "both"))
            patterns[group, pattern] += 1
        for direction, record in measurements.items():
            batches[name, group, direction].append(record)

    coverage = [dict(role=name, group=group, nuclei=n)
                for (name, group), n in sorted(counts.items())]
    summary, curves, margins = [], [], []
    for (name, group, direction), records in sorted(batches.items()):
        label = dict(role=name, group=group, direction=direction)
        progress = defaultdict(Counter)
        costs = defaultdict(list)
        totals = Counter()
        for rows, timing, margin in records:
            totals.update(nuclei=1, extendable=int(len(rows) > 1), initial=rows[0]["ok"],
                          final=rows[-1]["ok"], frames=rows[-1]["frames"],
                          initial_hits=rows[0]["hits"], final_hits=rows[-1]["hits"])
            for i, row in enumerate(rows):
                progress[i].update(row)
                progress[i]["nuclei"] += 1
                progress[i]["left_added"] += int(i > 0 and row["left"] > rows[i-1]["left"])
                progress[i]["right_added"] += int(i > 0 and row["right"] > rows[i-1]["right"])
            for event, step in timing.items():
                totals[event] += int(step is not None)
                if step is not None:
                    progress[step][event] += 1
            if margin is not None:
                costs[timing["loss"]].append(margin)
        summary.append(dict(**label, **totals))
        fields = ("nuclei", "left_added", "right_added", "frames", "hits", "ok",
                  "changed", "change", "loss", "recovery", "persistent")
        for i, step in sorted(progress.items()):
            curves.append(dict(**label, step=i, **{key: step[key] for key in fields}))
        for i, values in sorted(costs.items()):
            means = {key: round(float(np.mean([m[key] for m in values])), 6)
                     for key in values[0]}
            margins.append(dict(**label, step=i, nuclei=len(values), **means))
    paired = [dict(group=group, left=l, right=r, both=b, nuclei=count)
              for (group, (l, r, b)), count in sorted(patterns.items())]
    return dict(coverage=coverage, summary=summary, curves=curves, margins=margins,
                paired=paired)


def cases():
    for audio, ref in development(ROOT/"trained_models/private_vowels_431"):
        if ref is not None:
            yield from analyze(*replay(audio), ref)


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    tables = aggregate(cases())
    verify()
    output.mkdir(mode=0o700)
    for name, rows in tables.items():
        write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
