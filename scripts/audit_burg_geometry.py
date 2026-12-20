"""4.8.7: paired root geometry, order by order, on the synthetic panel."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_formant_bottlenecks as previous
from scripts.audit_formant_limits import split_limits
from signal_lab.burg_geometry import acoustic, continuity, correspondence, coverage, extract, topology
from signal_lab.formant_motion import BARRIERS
from signal_lab.pole_models import ORDERS

prior = previous.prior
MANIFEST = "f9e771ab137bf0c523c473a520e57c230e98f1a04d70680b2172e800f8cd1ba9"
ROLES = ("F1", "F2", "F3")
MEANS = ("delta_hz", "abs_hz", "delta_deg", "abs_deg", "delta_r", "abs_r", "delta_bw")
CLASSES = ("angle_only", "width_only", "both", "neither")


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_bottlenecks_486.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.6 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def read(name):
    with (ROOT/"docs"/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def parity(rows, table, keys):
    reference = read(f"formant_motion_{table}_472.csv")
    actual = {tuple(str(row[k]) for k in keys): row for row in rows}
    for old in reference:
        key = tuple(old[k] for k in keys)
        new = actual.pop(key)
        if any(str(new[k]) != v for k, v in old.items()):
            raise ArithmeticError(f"4.7.2 mismatch: {key}")
    if any(row["role"] != "F1" for row in actual.values()):
        raise ArithmeticError("Unexpected motion rows")


def focus(config, i, clean, noisy, ref, mask, limits, details, spectra):
    poles = noisy.rows[i]["union"]
    hz = np.array([z.hz for z in poles])
    bw = np.array([z.bw for z in poles])
    split = split_limits(hz, bw, ref[i])
    expected = limits.pop((config, i))
    if any(str(v) != expected[k] for k, v in split.items()):
        raise ArithmeticError("4.8.6 limits mismatch")
    group = "viable" if split["in_range"] else ("wide" if split["stable"] else "absent")
    record = dict(config=config, frame=i, group=group, missing_stable=split["missing_stable"],
                  missing_range=split["missing_in_range"])
    for p in ORDERS:
        record[f"clean_{p}"] = clean.pairs[i][p]
        record[f"noisy_{p}"] = noisy.pairs[i][p]
    details.append(record)
    if group == "absent":
        return
    for k, role in enumerate(ROLES):
        if group == "wide" and role not in record["missing_range"].split("+"):
            continue
        target = ref[i, k]
        options = [(p, z) for p in ORDERS for z in noisy.rows[i][p] or ()
                   if abs(z.hz-target) <= 100 and 100 <= z.hz <= 3750
                   and (z.bw > 600 if group == "wide" else z.admitted)]
        if not options:
            raise ArithmeticError("Missing focal pole")
        options.sort(key=lambda item: (abs(item[1].hz-target), item[1].bw, item[0]))
        for index, (order, pole) in enumerate(options):
            metrics = acoustic(clean.spectrum[i], noisy.spectrum[i], pole.hz)
            spectra.append(dict(config=config, frame=i, group=group, role=role,
                                order=order, representative=int(index == 0), target=target,
                                hz=pole.hz, bw=pole.bw, radius=pole.radius, **metrics,
                                **continuity(noisy.rows, ref, mask, i, order, k)))


def collect(groups, clean, noisy, level, vowel, ref, regions):
    if not np.array_equal(clean.times, noisy.times):
        raise ArithmeticError("Unpaired time axes")
    for region in ("transition", "steady"):
        labels = list(product((level,), ("all", vowel), ("voiced", region)))
        for i in np.flatnonzero(regions[region]):
            changes = {p: topology(clean, noisy, i, p) for p in ORDERS}
            for p, counts in changes.items():
                for label in labels:
                    groups["topology"][label+(p,)].update(counts)
            for k, role in enumerate(ROLES):
                target = ref[i, k]
                data = {p: coverage(clean.rows[i][p], noisy.rows[i][p], target, noisy.periodic[i])
                        for p in (*ORDERS, "union")}
                present = sum(data[p][0]["noisy"] for p in ORDERS)
                for p, (c, source) in data.items():
                    c["exclusive"] = int(c["noisy"] and present == 1)
                    for label in labels:
                        groups["availability"][label+(role, p)].update(c)
                    if p == "union" or source is None:
                        continue
                    delta = correspondence(clean.rows[i][p], noisy.rows[i][p], source, target)
                    status = "retained" if c["noisy"] else "lost"
                    for label in labels:
                        groups["motion"][label+(role, p, status)].update(delta)
                        if data["union"][0]["absent"]:
                            groups["absent"][label+(role, p)].update(changes[p])
                            groups["absent"][label+(role, p)].update(delta)


def fields(c, keys):
    return {k: c[k] for k in keys}


def summary(groups):
    tables = dict(topology=[], availability=[], motion=[], absent=[])
    topo = ("frames", "gate", "unresolved", "comparable", "clean_pairs", "noisy_pairs",
            "clean_real", "noisy_real", "fewer", "same", "more", "removed", "added")
    for (s, v, region, p), c in groups["topology"].items():
        if (c["comparable"]+c["gate"]+c["unresolved"] != c["frames"]
                or c["fewer"]+c["same"]+c["more"] != c["comparable"]
                or c["clean_pairs"]+c["added"]-c["removed"] != c["noisy_pairs"]
                or any(2*c[t+"_pairs"]+c[t+"_real"] != p*c["comparable"] for t in ("clean", "noisy"))):
            raise ArithmeticError("Invalid root counts")
        tables["topology"].append(dict(snr=s, vowel=v, region=region, order=p, **fields(c, topo)))
    for key, c in groups["availability"].items():
        s, v, region, role, p = key
        label = dict(snr=s, vowel=v, region=region, role=role, order=p)
        keys = ("frames", "clean", "noisy", "retained", "gained", "lost", "exclusive")
        if (c["lost"] != sum(c[b] for b in BARRIERS) or c["clean"] != c["retained"]+c["lost"]
                or c["noisy"] != c["retained"]+c["gained"]):
            raise ArithmeticError("Unbalanced coverage")
        tables["availability"].append(dict(**label, **fields(c, keys+BARRIERS)))
        if p == "union":
            continue
        a = groups["absent"][key]
        if a["pairs"]+a["unpaired"] != a["frames"]:
            raise ArithmeticError("Unbalanced missing anchors")
        tables["absent"].append(dict(**label, **fields(a, topo+("pairs", "unpaired")+CLASSES)))
        for status in ("retained", "lost"):
            m = groups["motion"][key+(status,)]
            if (m["pairs"]+m["unpaired"] != c[status] or sum(m[k] for k in CLASSES) != m["pairs"]
                    or m["crossed"] != m["both"]+m["width_only"]):
                raise ArithmeticError("Unbalanced motion")
            means = {k: round(m[k]/m["pairs"], 7) if m["pairs"] else "" for k in MEANS}
            tables["motion"].append(dict(**label, status=status, **means,
                                         **fields(m, ("pairs", "unpaired", "crossed")+CLASSES)))
    keys = ("snr", "vowel", "region", "role", "order")
    parity(tables["availability"], "availability", keys)
    parity(tables["motion"], "motion", keys+("status",))
    return tables


def acoustic_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        for role in ("all", row["role"]):
            grouped[row["group"], role, str(row["order"])].append(row)
            if row["representative"]:
                grouped[row["group"], role, "union"].append(row)
    results = []
    for (group, role, order), items in sorted(grouped.items()):
        medians = {"median_"+k: round(median(r[k] for r in items), 5)
                   for k in ("bw", "radius", "support_db", "contrast_db", "local_snr_db")}
        results.append(dict(group=group, role=role, order=order, poles=len(items),
                            supported=sum(r["supported"] for r in items),
                            noise_dominant=sum(r["local_snr_db"] < 0 for r in items),
                            covered=sum(r["covered"] for r in items),
                            neighbors=sum(r["neighbors"] for r in items), **medians))
    return results


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    limits = {(int(r["config"]), int(r["frame"])): r for r in read("formant_bottlenecks_limits_486.csv")}
    groups = defaultdict(lambda: defaultdict(Counter))
    details, spectra = [], []
    expected = product(prior.conditions(), prior.SNR)
    for j, ((condition, level, audio), key) in enumerate(zip(prior.stimuli(), expected, strict=True)):
        if key != (condition, level):
            raise ArithmeticError("Unexpected panel order")
        bank = extract(audio)
        if level is None:
            clean = bank
            continue
        ref, regions = condition.reference(bank.times), prior.masks(bank.times)
        collect(groups, clean, bank, str(level), condition.vowel, ref, regions)
        if condition.vowel == "i" and level == 10:
            for i in np.flatnonzero(regions["transition"]):
                focus(j//len(prior.SNR)+1, i, clean, bank, ref, regions["transition"],
                      limits, details, spectra)
        if (j+1) % 120 == 0:
            print(f"Processed {j+1} stimuli", flush=True)
    if limits or Counter(r["group"] for r in details) != {"absent": 130, "wide": 75, "viable": 83}:
        raise ArithmeticError("Incorrect 4.8.6 cohort")
    result = summary(groups)
    result.update(focus=details, poles=spectra, acoustics=acoustic_summary(spectra))
    verify()
    output.mkdir(mode=0o700)
    for name, rows in result.items():
        prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
