"""4.7.2: compare each noisy Burg bank to its clean counterpart."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_formant_origins as origins
from signal_lab.controlled_speech import SNR, conditions, stimuli
from signal_lab.formant_motion import (BARRIERS, ORDERS, anchor, barrier, convergence,
                                       extract, motion)

MANIFEST = "94aa86e90f2d4f1fc2633e9024b254a0fc51958223dbe8666199d3c23ea742b1"
MEANS = ("delta_hz", "abs_hz", "delta_deg", "abs_deg", "delta_r", "abs_r", "delta_bw")


def verify():
    origins.verify()
    manifest = ROOT/"docs/formant_origins_471.sha256"
    digest = origins.prior.digest
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.7.1 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def check_origins(groups):
    for table, rows in origins.tables(groups).items():
        with (ROOT/f"docs/formant_origins_{table}_471.csv").open(newline="") as stream:
            for expected, row in zip(csv.DictReader(stream), rows, strict=True):
                if expected != {k: str(v) for k, v in row.items()}:
                    raise ValueError(f"4.7.1 parity failure in {table}")


def compare(clean, noisy, target, periodic, losses):
    """Yield additive counts by table and dimensions, for one matched frame."""
    initial = {p: [anchor(row, t) for t in target] for p, row in clean.items()}
    current = {p: [anchor(row, t) for t in target] for p, row in noisy.items()}
    for k, role in ((1, "F2"), (2, "F3")):
        support = sum(current[p][k] is not None for p in ORDERS)
        for p, row in noisy.items():
            src = initial[p][k]
            had, has = src is not None, current[p][k] is not None
            c = Counter(frames=1, clean=int(had), noisy=int(has), retained=int(had and has),
                        gained=int(has and not had), lost=int(had and not has),
                        exclusive=int(has and support == 1))
            if had and not has:
                c[barrier(row, target[k], periodic)] += 1
            yield "availability", (role, p), c
            if p == "union":
                if losses[k] and not has:
                    cause = barrier(row, target[k], periodic)
                    yield "linked", (role,), Counter({cause: 1})
                else:
                    yield "linked", (role,), Counter()
            elif had:
                yield "motion", (role, p, "retained" if has else "lost"), motion(clean[p], row, src)
    for p in ORDERS:
        for j, pair in enumerate(("F1_F2", "F2_F3")):
            eligible, shared, covers = convergence(*initial[p][j:j+2], noisy[p])
            left = current[p][j] is None
            right = current[p][j+1] is None
            yield "convergence", (pair, p), Counter(
                eligible=int(eligible), shared=int(shared), covers=int(covers),
                left_loss=int(shared and left), right_loss=int(shared and right),
                both_lost=int(shared and left and right))


def collect(groups, snr, vowel, regions, fit, frames, reference, clean, noisy, baseline):
    for region in ("transition", "steady"):
        for i in np.flatnonzero(regions[region]):
            losses = baseline[i] & ~(abs(fit.smoothed[i]-reference[i]) <= 100)
            for table, dims, counts in compare(clean[i], noisy[i], reference[i],
                                               frames[i].periodic, losses):
                for v, part in product(("all", vowel), ("voiced", region)):
                    groups[table][snr, v, part, *dims].update(counts)


def fields(c, names):
    return {name: c[name] for name in names}


def tables(groups, old):
    rows = {key: [] for key in ("availability", "motion", "linked", "convergence")}
    for key, c in groups["availability"].items():
        snr, v, part, role, order = key
        label = dict(snr=snr, vowel=v, region=part, role=role)
        ref = old[snr, v, part, role]
        if (c["frames"] != ref["frames"] or c["clean"] != c["retained"]+c["lost"]
                or c["noisy"] != c["retained"]+c["gained"]
                or c["lost"] != sum(c[b] for b in BARRIERS)):
            raise ArithmeticError(f"Invalid coverage: {key}")
        names = ("frames", "clean", "noisy", "retained", "gained", "lost", "exclusive")
        rows["availability"].append(dict(**label, order=order, **fields(c, names+BARRIERS)))
        if order == "union":
            z = groups["linked"][key[:-1]]
            if (z["gate"] != ref["new_nonperiodic"]
                    or z["unresolved"]+z["absent"] != ref["new_no_pole"]
                    or sum(z[b] for b in ("frequency", "wide", "narrow", "mixed")) != ref["new_range_bw"]
                    or z["support"] != ref["new_support"]):
                raise ArithmeticError(f"Unmatched final loss: {key}")
            rows["linked"].append(dict(**label, new=ref["new"], **fields(z, BARRIERS)))
            continue
        for status in ("retained", "lost"):
            m = groups["motion"][key+(status,)]
            if m["pairs"]+m["unpaired"] != c[status]:
                raise ArithmeticError(f"Unmatched anchors: {key}")
            means = {k: round(m[k]/m["pairs"], 7) if m["pairs"] else "" for k in MEANS}
            rows["motion"].append(dict(**label, order=order, status=status,
                                       **fields(m, ("pairs", "unpaired", "crossed")), **means))
    for (snr, v, part, pair, order), c in groups["convergence"].items():
        rows["convergence"].append(dict(snr=snr, vowel=v, region=part, pair=pair, order=order,
                                        **fields(c, ("eligible", "shared", "covers", "left_loss",
                                                     "right_loss", "both_lost"))))
    return rows


def run(output):
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    verify()
    old = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(Counter))
    expected = product(conditions(), SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(stimuli(), expected, strict=True), 1):
        if key != (condition, level):
            raise ValueError("Unpaired conditions")
        fit, frames = origins.replay(audio)
        bank = extract(audio, frames)
        regions = origins.prior.masks(fit.times)
        ref = condition.reference(fit.times)
        if level is None:
            clean, clean_out = bank, {}
            baseline = abs(fit.smoothed-ref) <= 100
        else:
            collect(groups, str(level), condition.vowel, regions, fit, frames, ref,
                    clean, bank, baseline)
        origins.collect(old, condition, str(level or "clean"), regions, fit, frames, ref, clean_out)
        if i % 120 == 0:
            print(f"Processed {i} stimuli", flush=True)
    check_origins(old)
    results = tables(groups, old)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results.items():
        origins.prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
