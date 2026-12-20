"""4.7.4: paired /u/ noise factorial, using the unchanged 4.5 tracker."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_formant_energy as prior
from scripts.benchmark_controlled_formants import digest, masks, write_csv
from signal_lab.formant_origins import replay
from signal_lab.controlled_speech import SNR, conditions, stimuli
from signal_lab.formant_energy import spectra
from signal_lab.formant_highband import CELLS, GEOMETRY, HIGH, LOW, contrast, mixtures, observe
from signal_lab.formant_motion import extract

MANIFEST = "812dff84451e46a166b3481e7cd56cbd7bd267462ab898a7e133121d2b0f054c"
SPECTRAL = ("raw_f2", "pre_f2", "raw_high", "pre_high")
EDGES = tuple(((lo, 20), (lo, 10)) for lo in LOW) + tuple(((20, hi), (10, hi)) for hi in HIGH)


def verify():
    prior.verify()
    manifest = ROOT/"docs/formant_energy_473.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.7.3 manifest")
    for line in manifest.read_text().splitlines():
        expected, path = line.split("  ")
        if digest(ROOT/path) != expected:
            raise ValueError(f"Changed frozen file: {path}")


def check_controls(data):
    """Recreate every published /u/ row, including paired spectral changes."""
    for table, groups in data.items():
        pending = {key for key in groups if "u" in key}
        with (ROOT/f"docs/formant_energy_{table}_473.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["vowel"] != "u":
                    continue
                key = ("u", row["region"])
                if table != "changes":
                    key = (int(row["snr"]), *key)
                if table == "bands":
                    key += (row["band"],)
                    values = dict(frames=len(groups[key]), **prior.mean_fields(groups[key], prior.LEVEL_FIELDS))
                else:
                    key += (row["role"], row["status"])
                    values = prior.summary(groups[key], changes=table == "changes")
                pending.remove(key)
                if any(row[k] != str(v) for k, v in values.items()):
                    raise ArithmeticError(f"Control failed: {table}, {key}")
        if pending:
            raise ArithmeticError("Extra control rows")


def panel():
    stream = iter(stimuli())
    for cond in conditions():
        versions = []
        for expected in SNR:
            actual, level, wave = next(stream)
            if actual != cond or level != expected:
                raise ValueError("Mismatched condition")
            versions.append(wave)
        if cond.vowel == "u":
            yield cond, versions
    if next(stream, None) is not None:
        raise ValueError("Extra stimuli")


def evaluate(condition, versions, controls):
    dry = versions[0]
    base, frames = replay(dry)
    clean = extract(dry, frames)
    dry_fft = spectra(dry)
    regions = masks(base.times)
    indices = np.flatnonzero(regions["transition"] | regions["steady"])
    ref = condition.reference(base.times)
    previous = {"audio": dry}
    cells = {}
    for cell, audio in mixtures(*versions):
        fit, frames = replay(audio)
        bank = extract(audio, frames)
        if not np.array_equal(base.times, fit.times):
            raise ArithmeticError("Changed frame grid")
        if cell[0] == cell[1]:
            prior.collect(controls, condition, cell[0], regions, fit, ref, clean, bank,
                          dry_fft, audio, previous)
        cells[cell] = observe(dry_fft, audio, fit, bank, clean, ref, indices)
    for j, i in enumerate(indices):
        region = "steady" if regions["steady"][i] else "transition"
        yield region, {key: rows[j] for key, rows in cells.items()}


def aggregate(groups, differences, region, values, config):
    for role in ("F2", "F3"):
        for cell, rows in values.items():
            groups[region, role, cell].append(rows[role])
        for start, end in EDGES:
            change = contrast(values[start][role], values[end][role], config)
            key = region, role, start, end
            differences[key+("all",)].append(change)
            if start[0] == end[0] and abs(change["pre_f2"]) <= .1:
                differences[key+("local",)].append(change)


def totals(items, names):
    return {k: sum(int(r[k]) for r in items) for k in names}


def paired(items):
    matched = [r for r in items if "delta_hz" in r]
    by_config = defaultdict(list)
    for row in matched:
        by_config[row["config"]].append(row["delta_hz"])
    signed = np.array([np.mean(vals) for vals in by_config.values()])
    out = dict(frames=len(items), pairs=len(matched), positive=int((signed > 0).sum()),
               negative=int((signed < 0).sum()), zero=int((signed == 0).sum()),
               **totals(items, ("candidate_loss", "candidate_gain", "hit_loss", "hit_gain")),
               **prior.mean_fields(matched, GEOMETRY), **prior.mean_fields(items, SPECTRAL))
    for key in ("raw_f2", "pre_f2", "relative"):
        abs_values = [abs(r[key]) for r in items]
        out["mean_abs_"+key] = round(float(np.mean(abs_values)), 6) if items else ""
        out["max_abs_"+key] = round(float(max(abs_values)), 6) if items else ""
    return out


def tables(groups, differences):
    cells, comparisons = [], []
    for region, role in product(("steady", "transition"), ("F2", "F3")):
        n = 672 if region == "steady" else 288
        for cell in CELLS:
            items = groups[region, role, cell]
            if len(items) != n:
                raise ArithmeticError("Incomplete cell")
            matched = [x for x in items if "delta_hz" in x]
            cells.append(dict(region=region, role=role, low=cell[0], high=cell[1], frames=n,
                              **totals(items, ("candidate", "detected", "hit")), pairs=len(matched),
                              **prior.mean_fields(matched, GEOMETRY), **prior.mean_fields(items, SPECTRAL)))
        for start, end in EDGES:
            high = start[0] == end[0]
            for scope in (("all", "local") if high else ("all",)):
                result = paired(differences[region, role, start, end, scope])
                if scope == "all":
                    if result["frames"] != n:
                        raise ArithmeticError("Incomplete comparison")
                    for name in ("candidate", "hit"):
                        delta = sum(x[name] for x in groups[region, role, end])-sum(
                            x[name] for x in groups[region, role, start])
                        if delta != result[name+"_gain"]-result[name+"_loss"]:
                            raise ArithmeticError("Unpaired gains/losses")
                comparisons.append(dict(region=region, role=role, changed="high" if high else "low",
                                        fixed=start[0] if high else start[1], scope=scope, **result))
    return dict(cells=cells, comparisons=comparisons)


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    controls = {name: defaultdict(list) for name in ("bands", "groups", "changes")}
    groups, differences = defaultdict(list), defaultdict(list)
    for config, (condition, versions) in enumerate(panel(), 1):
        for region, values in evaluate(condition, versions, controls):
            aggregate(groups, differences, region, values, config)
        if config % 12 == 0:
            print(f"Processed {config} configurations", flush=True)
    check_controls(controls)
    results = tables(groups, differences)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results.items():
        write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
