"""4.3.4: verify the frozen predictions and report paired temporal controls."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_uno_timing import inputs
from scripts.benchmark_uno_adaptive import aggregate
from scripts.uno_secondary import verified
from scripts.vowel_agreement import consensus
from signal_lab.uno_adaptive import check_baseline, localize

MANIFEST = "cb72cb52521d18ebef82823ccae671b2bbe81a5b9fed28e5d733f3f64b5e82bf"
CENTERS = "58d0810629dbe084608af57a414b95bb28c0f0faea94ee2ca03efcdfb90e5220"
PAIR = ("original", "early")


def verify_code():
    raw = (ROOT/"docs/uno_b_434.sha256").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Unexpected variant B manifest")
    for line in raw.decode().splitlines():
        digest, name = line.split("  ", 1)
        if sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed frozen input: {name}")


def predict(cases):
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["case", *PAIR])
    results = []
    for i, (_, x) in enumerate(cases, 1):
        p = localize(x)
        check_baseline(x, p)
        writer.writerow([f"U{i:02}", *(p[m].center if p[m] else "" for m in PAIR)])
        results.append(p)
    if sha256(buf.getvalue().encode()).hexdigest() != CENTERS:
        raise ValueError("Centers differ from pre-reading predictions")
    return results


def paired_rows(predictions, groups, previous):
    """Use the prior consensus only for membership, never as the zoom target."""
    if len(previous) != len(predictions):
        raise ValueError("Missing previous cohort membership")
    for label, refs in groups.items():
        for row in aggregate(predictions, refs, label):
            if row["method"] in PAIR:
                yield row
    for label, member in (("prior_four", True), ("outside_four", False)):
        ids = [i for i, old in enumerate(previous) if old == member]
        subset = [predictions[i] for i in ids]
        marks = [groups["zoom"][i] for i in ids]
        for row in aggregate(subset, marks, label):
            if row["method"] in PAIR:
                yield row


def agreement(groups):
    rows = []
    for sound in "uno":
        a, b = ([sound in r for r in groups[key]] for key in ("zoom_a", "zoom_b"))
        both = sum(x and y for x, y in zip(a, b))
        rows.append(dict(region=sound, reader_a=sum(a), reader_b=sum(b), both=both,
                         shared=sum(sound in r for r in groups["zoom"])))
    return rows


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(source, secondary, output):
    verify_code()
    cases, a, b = inputs(source)
    predictions = predict(cases)
    groups = verified(secondary, cases)
    previous = [consensus(a[k], b[k]) is not None for k, _ in cases]
    if sum(previous) != 4:
        raise ValueError("Unexpected development membership")
    rows = list(paired_rows(predictions, groups, previous))
    output.mkdir(mode=0o700, exist_ok=False)
    write_csv(output/"paired.csv", rows)
    write_csv(output/"agreement.csv", agreement(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "secondary", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
