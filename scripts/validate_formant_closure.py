"""4.12: frozen five-vowel development panels. No individual records are written."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_innovation_kalman as prior
from scripts import validate_formants_462 as human
from scripts.benchmark_controlled_formants import Totals, digest, masks, measure
from signal_lab.controlled_speech import SNR, conditions, stimuli
from signal_lab.f3_kalman import BANKS, infer
from signal_lab.innovation_kalman import POLICIES, track
from signal_lab.robust_lpc import SELECTORS
from signal_lab.smoothing_context import widths

MANIFEST = "4ce0c064a73a36d2fffb9fd057e8e587b085566f17c1ff50a368a8965cde8a7c"
DOCS = ROOT/"docs"
PANEL = ROOT/"trained_models/private_formants_462/panel"
METHODS = tuple(product(BANKS, SELECTORS, POLICIES))
BASE = ("Burg", "4.5", "fixed")
VOWELS = tuple("aeiou")
LABEL = ("bank", "selector", "policy")


def verify():
    prior.verify()
    manifest = DOCS/"formant_innovation_411.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.11 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def predict(wave):
    times, models = infer(wave)
    result = {}
    for bank, model in models.items():
        for selector, path in model.paths.items():
            out = track(path.measured, widths(path, model.pools))
            if not np.array_equal(out.final[0], path.final, equal_nan=True):
                raise ArithmeticError("Fixed trajectory changed")
            for policy, y in zip(POLICIES, out.final, strict=True):
                if not np.array_equal(np.isfinite(y), np.isfinite(path.final)):
                    raise ArithmeticError("Adaptive filter changed coverage")
                result[bank, selector, policy] = y
    return times, result


def label(method):
    return dict(zip(LABEL, method, strict=True))


def method_of(row):
    return tuple(row[k] for k in LABEL)


def fixed(method):
    return (*method[:2], "fixed")


def archive(filename):
    with (DOCS/filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_fields(row, ref, keys):
    if any(str(row[k] if row[k] is not None else "") != ref[k] for k in keys):
        raise ArithmeticError("Frozen aggregate mismatch")


def synthetic():
    totals = defaultdict(Totals)
    local = defaultdict(Counter)
    for (c, snr, wave), expected in zip(stimuli(), product(conditions(), SNR), strict=True):
        if expected != (c, snr):
            raise ValueError("Changed synthetic panel")
        times, series = predict(wave)
        target, regions = c.reference(times), masks(times)
        hits = {m: (abs(y-target) <= 100).all(axis=1) for m, y in series.items()}
        for m, y in series.items():
            for part in ("transition", "steady"):
                region = regions[part]
                item = measure(y, target, region, hits[BASE])
                delta = hits[m].astype(int)-hits[fixed(m)].astype(int)
                gain = int((delta[region] == 1).sum())
                loss = int((delta[region] == -1).sum())
                for level, vowel, scope in product(("all", str(snr or "clean")),
                                                   ("all", c.vowel), (part, "voiced")):
                    key = level, vowel, scope, m
                    totals[key].add(item, count_clip=scope == part or part == "transition")
                    local[key].update(fixed_gains=gain, fixed_losses=loss)
    rows = []
    for key, item in totals.items():
        level, vowel, scope, m = key
        ref = totals[level, vowel, scope, BASE]
        control = totals[level, vowel, scope, fixed(m)]
        if (item.frames != ref.frames or item.detected != control.detected
                or item.joint100-ref.joint100 != item.gains-item.losses
                or item.joint100-control.joint100 != local[key]["fixed_gains"]-local[key]["fixed_losses"]):
            raise ArithmeticError("Unpaired synthetic observations")
        rows.append(dict(snr=level, vowel=vowel, region=scope, **label(m),
                         **item.row(True), **local[key]))
    # Historical 4.8 uses the same reference and the same jump convention.
    controls = {(r["snr"], r["vowel"], r["region"], r["selector"]): r for r in rows
                if r["bank"] == "Burg" and r["policy"] == "fixed"}
    for r in archive("formant_consensus_joint_48.csv"):
        if r["method"] in SELECTORS:
            key = r["snr"], r["vowel"], r["region"], r["method"]
            check_fields(controls.pop(key), r, r.keys()-{"method"})
    if controls or len(rows) != 1152:
        raise ArithmeticError("Incomplete synthetic controls")
    return rows


def real_metrics(dataset, method, tracks):
    annotated = [r for r in dataset if r is not None]
    row = dict(**label(method), **tracks, clips=len(dataset), intervals=len(annotated))
    for i in range(3):
        refs = [e[method] for t, e in annotated if np.isfinite(t[i])]
        errors = [e[i] for e in refs if e is not None]
        row[f"refs_f{i+1}"] = len(refs)
        row[f"measured_f{i+1}"] = len(errors)
        row[f"hits_f{i+1}"] = sum(int(x <= 100) for x in errors)
        row[f"mae_f{i+1}"] = round(float(np.mean(errors)), 3) if errors else None
    for start, name in ((1, "upper"), (0, "joint")):
        refs = [e for t, e in annotated if np.isfinite(t[start:]).all()]
        def hit(m):
            return np.array([e[m] is not None and (e[m][start:] <= 100).all() for e in refs], bool)
        found = hit(method)
        row[name+"_refs"] = len(refs)
        row[name+"_measured"] = sum(e[method] is not None for e in refs)
        row[name+"_hits"] = int(found.sum())
        for prefix, control in (("", BASE), ("fixed_", fixed(method))):
            baseline = hit(control)
            row[name+"_"+prefix+"gains"] = int((found & ~baseline).sum())
            row[name+"_"+prefix+"losses"] = int((~found & baseline).sum())
    return row


def check_real(rows):
    base = {(r["sheet"], r["vowel"]): r for r in rows if method_of(r) == BASE}
    if len(base) != 18 or len(rows) != 288:
        raise ArithmeticError("Incomplete recording panel")
    for name in ("coverage", "trajectories", "metrics", "joint"):
        for ref in archive(f"formant_validation_{name}_462.csv"):
            if ref.get("method", "4.5") != "4.5":
                continue
            row = base[ref.get("sheet", "consensus"), ref["vowel"]]
            if name == "coverage":
                check_fields(dict(row, f1=row["refs_f1"], f2=row["refs_f2"], f3=row["refs_f3"],
                                  f2_f3=row["upper_refs"]), ref, ref.keys())
            elif name == "trajectories":
                check_fields(row, ref, ref.keys()-{"method"})
            elif name == "joint":
                check_fields(dict(references=row["upper_refs"], measured=row["upper_measured"],
                                  hits=row["upper_hits"]), ref, ("references", "measured", "hits"))
            else:
                suffix = "_f"+ref["formant"]
                check_fields(dict(references=row["refs"+suffix], measured=row["measured"+suffix],
                                  within100=row["hits"+suffix], mae_hz=row["mae"+suffix]),
                             ref, ("references", "measured", "within100", "mae_hz"))


def recordings():
    a, b = human.locked(PANEL)
    cases, signature = human.panel()
    if len(cases) != 100 or json.loads((PANEL/"freeze.json").read_text())["panel"] != signature:
        raise ValueError("Changed development panel")
    data, tracks = defaultdict(list), defaultdict(Counter)
    for code, word, samples in cases:
        times, series = predict(samples)
        for m, y in series.items():
            counts = human.trajectory(y)
            for vowel in ("all", human.WORDS[word]):
                tracks[vowel, m].update(counts)
        refs = (human.consensus(a[code], b[code]), a[code], b[code])
        for sheet, ref in zip(human.SHEETS, refs, strict=True):
            errors = human.errors(times, series, ref)
            for vowel in ("all", human.WORDS[word]):
                data[sheet, vowel].append(errors)
    if human.locked(PANEL) != (a, b):
        raise ValueError("Changed readings")
    rows = []
    for sheet in human.SHEETS:
        for m in METHODS:
            values = {v: real_metrics(data[sheet, v], m, tracks[v, m]) for v in ("all", *VOWELS)}
            rates = [values[v]["upper_hits"]/values[v]["upper_refs"] for v in VOWELS
                     if values[v]["upper_refs"]]
            for v, r in values.items():
                macro = round(100*float(np.mean(rates)), 3) if v == "all" and len(rates) == 5 else None
                rows.append(dict(sheet=sheet, vowel=v, macro_percent=macro, **r))
    check_real(rows)
    return rows


def decisions(synthetic_rows, real_rows):
    synth = {(method_of(r), r["snr"], r["vowel"], r["region"]): r for r in synthetic_rows}
    real = {(method_of(r), r["sheet"], r["vowel"]): r for r in real_rows}
    results = []
    for m in METHODS:
        if m == BASE:
            continue
        failures, gaps = [], []

        def require(ok, name):
            if not ok:
                failures.append(name)

        for vowel in ("all", *VOWELS):
            for source, table, key, hit in (
                ("synthetic", synth, ("all", vowel, "voiced"), "joint100"),
                ("real", real, ("consensus", vowel), "upper_hits"),
            ):
                row, base = table[m, *key], table[BASE, *key]
                prefix = f"{source}:{vowel}:"
                require(row[hit]-base[hit] >= int(vowel == "all"), prefix+"hits")
                require(row["detected"] >= base["detected"], prefix+"coverage")
                require(row["jumps"] <= base["jumps"], prefix+"jumps")
                if source == "real":
                    for field in ("upper_measured", "measured_f1", "measured_f2", "measured_f3"):
                        require(row[field] >= base[field], prefix+field)
                    if vowel != "all" and min(row["upper_measured"], base["upper_measured"]) < 5:
                        gaps.append(vowel)
                if vowel == "all":
                    for k in ("mae_f1", "mae_f2", "mae_f3"):
                        require(row[k] is not None and base[k] is not None and row[k] <= base[k], prefix+k)
        for level, part in (("clean", "voiced"), ("20", "voiced"), ("10", "voiced"),
                            ("all", "transition"), ("all", "steady")):
            key = level, "all", part
            require(synth[m, *key]["joint100"] >= synth[BASE, *key]["joint100"],
                    f"synthetic:{level}:{part}:hits")
        for sheet in human.SHEETS[1:]:
            require(real[m, sheet, "all"]["upper_hits"] >= real[BASE, sheet, "all"]["upper_hits"],
                    f"real:{sheet}:hits")
        results.append(dict(**label(m), performance_ok=int(not failures),
                            coverage_ok=int(not gaps), eligible=int(not failures and not gaps),
                            insufficient=" ".join(gaps), failures=" ".join(failures)))
    return results


def run(output, synthetic_only=False):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    output.mkdir(mode=0o700)
    tables = {"synthetic": synthetic()}
    print("Synthetic controls verified", flush=True)
    if not synthetic_only:
        tables["real"] = recordings()
        tables["decision"] = decisions(tables["synthetic"], tables["real"])
        print("Sealed development controls verified", flush=True)
    verify()
    for name, rows in tables.items():
        human.write_csv(output/f"{name}.csv", rows)
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--synthetic-only", action="store_true")
    run(**vars(parser.parse_args()))
