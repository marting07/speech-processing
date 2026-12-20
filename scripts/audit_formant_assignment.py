"""4.5.1: reproduce 4.5 then export aggregate diagnostics on development only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_formant_tracking import development, nuclei, scores, write_csv
from signal_lab.formant_assignment import EPS, inspect, joint_loss, replay

MANIFEST = "cfbc338ba0fae8383f10194d7aadb106d43ff207b672f5b7fac1b87f1290db6a"


def verify(root=ROOT):
    manifest = (root/"docs/formant_tracking_45.sha256").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Changed 4.5 manifest")
    for line in manifest.decode().splitlines():
        expected, name = line.split("  ")
        if sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed frozen file: {name}")


def summarize(dataset):
    cases = Counter()
    changes = Counter()
    frames = defaultdict(list)
    affected = Counter()
    joint = Counter(nuclei=0, feasible=0)
    totals = Counter()
    for x, ref in dataset:
        if ref is None:
            continue
        fit, pools, path = replay(x)
        results = list(inspect(fit, pools, path, ref))
        if len(results) == 2 and all(r[1] == "lost" for r in results):
            stats, margin = joint_loss(fit, pools, path, ref)
            joint["nuclei"] += 1
            joint.update(stats)
            if margin is not None:
                joint["feasible"] += 1
                totals.update(margin)
        for k, group, change, rows in results:
            key = (k, group)
            cases[key] += 1
            changes[k, group, change] += 1
            frames[key].extend(rows)
            for status in {r["status"] for r in rows}:
                affected[k, group, status] += 1

    coverage, details, margins = [], [], []
    for k in (2, 3):
        for group in ("abstain", "both_hit", "lost", "recovered", "both_miss"):
            key = (k, group)
            label = dict(formant=k, group=group)
            rows = frames[key]
            coverage.append(dict(**label, nuclei=cases[key], frames=len(rows),
                                 smooth_losses=changes[k, group, -1],
                                 smooth_gains=changes[k, group, 1]))
            if not rows:
                continue
            for status in ("gap", "hit", "absent", "blocked", "omitted"):
                subset = [r for r in rows if r["status"] == status]
                fields = ("local_hit", "below", "above", "in_f1", "in_f2", "in_f3",
                          "matches_other", "no_known_match", "no_control")
                details.append(dict(**label, status=status, nuclei=affected[k, group, status],
                                    frames=len(subset), **{
                                        name: sum(int(r.get(name, False)) for r in subset)
                                        for name in fields}))
            omitted = [r for r in rows if r["status"] == "omitted"]
            if omitted:
                counts = Counter(r["reason"] for r in omitted)
                fields = ("point", "local", "edge_f1", "edge_f2", "edge_f3", "gap")
                margins.append(dict(**label, frames=len(omitted),
                    continuity=counts["continuity"], local=counts["local"],
                    neither_improves=counts["neither_improves"], ties=counts["tie"],
                    point_better=sum(int(r["point"] < -EPS) for r in omitted),
                    **{"mean_"+name: round(float(np.mean([r[name] for r in omitted])), 6)
                       for name in fields}))
    means = {"mean_"+key: round(float(v/joint["feasible"]), 6) for key, v in totals.items()}
    return dict(coverage=coverage, frames=details, margins=margins, joint=[dict(joint, **means)])


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    data = list(development(ROOT/"trained_models/private_vowels_431"))
    output.mkdir(mode=0o700)
    for name, rows in (("development", scores(("dev", "original", x, None) for x, _ in data)),
                       ("nuclei", nuclei(data))):
        table = output/f"{name}.csv"
        write_csv(table, list(rows))
        if table.read_bytes() != (ROOT/f"docs/formant_tracking_{name}_45.csv").read_bytes():
            raise ValueError(f"Failed to reproduce 4.5: {name}")
    for name, rows in summarize(data).items():
        write_csv(output/f"{name}.csv", rows)
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
