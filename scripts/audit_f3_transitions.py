"""4.10.1: read-only stage audit of 4.10. No signal synthesis or estimation."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_lpc_estimators as previous
from signal_lab.controlled_speech import conditions
from signal_lab.f3_noise import DRAWS, noise_seed
from signal_lab.f3_transitions import Hits, compare, reconcile

MANIFEST = "ca2add81a29c02834aa09b68b14e336893cb60bf55538e88bc85385a4a62b279"
VARIANTS = ("LPC-E", "LPC-H")
BANKS = ("Burg", *VARIANTS)
PANEL = {i: c for i, c in enumerate(conditions(), 1) if c.vowel == "i" and c.entry_db == 0}
KEY = ("split", "config", "level", "step", "selector", "bank")


def verify():
    previous.verify()
    manifest = ROOT/"docs/formant_estimators_410.sha256"
    digest = previous.baseline.prior.digest
    if digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.10 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed 4.10 file: {name}")


def read(name):
    with (ROOT/f"docs/formant_estimators_{name}_410.csv").open(newline="") as stream:
        yield from csv.DictReader(stream)


def pairs(rows):
    trials = defaultdict(dict)
    for r in rows:
        bank = r["bank"]
        if bank not in BANKS:
            continue
        config, draw, seed, step, frame = (int(r[k]) for k in ("config", "draw", "seed", "step", "frame"))
        key = config, draw, seed, r["level"], step, frame, r["selector"]
        if config not in PANEL or r["split"] != previous.zoom.panel.split(PANEL[config]):
            raise ValueError("Wrong configuration or split")
        if bank in trials[key]:
            raise ValueError("Duplicate observation")
        trials[key][bank] = Hits.read(r)
    for config, condition in PANEL.items():
        for level, step in previous.LEVELS:
            for draw in DRAWS if step else (0,):
                seed = noise_seed(config, draw) if step else 0
                for frame in range(8, 14):
                    for selector in previous.SELECTORS:
                        key = config, draw, seed, level, step, frame, selector
                        group = trials.pop(key, {})
                        if group.keys() != set(BANKS):
                            raise ValueError(f"Incomplete comparison: {key}")
                        for bank in VARIANTS:
                            yield condition, config, level, step, frame, selector, bank, group["Burg"], group[bank]
    if trials:
        raise ValueError("Unexpected observations")


def summarize(rows):
    totals, paths = defaultdict(Counter), Counter()
    for c, config, level, step, frame, selector, bank, burg, variant in pairs(rows):
        split = previous.zoom.panel.split(c)
        trial = level, step, selector, bank
        values = compare(burg, variant)
        paths[split, c.onset, *trial, burg.code(), variant.code()] += 1
        for part, cfg, length, onset, center in (
            ("all", "all", "all", "all", "all"),
            (split, "all", "all", "all", "all"),
            (split, "all", "all", c.onset, "all"),
            (split, "all", c.length_ratio, c.onset, "all"),
            (split, "all", "all", c.onset, frame),
            (split, config, c.length_ratio, c.onset, "all"),
        ):
            totals[part, cfg, *trial, length, onset, center].update(values)
    columns = (*KEY, "length_ratio", "onset", "frame")
    result = []
    for key, counts in totals.items():
        reconcile(counts)
        result.append(dict(zip(columns, key, strict=True), **counts))
    path_keys = ("split", "onset", "level", "step", "selector", "bank", "burg", "variant")
    histories = [dict(zip(path_keys, k, strict=True), n=n) for k, n in sorted(paths.items())]
    return result, histories


def check_reference(result, archive):
    actual = {tuple(str(r[k]) for k in KEY): r for r in result
              if r["config"] != "all" or r["onset"] == "all"}
    fields = ["n", *(name+suffix for name in Hits._fields for suffix in ("", "_gain", "_loss"))]
    n = 0
    for r in archive:
        if r["bank"] in VARIANTS and r["control"] == "Burg":
            key = tuple(r[k] for k in KEY)
            match = actual.pop(key, None)
            if match is None or any(match[k] != int(r[k]) for k in fields):
                raise ArithmeticError(f"4.10 paired totals mismatch: {key}")
            n += 1
    if actual or n != 864:
        raise ArithmeticError("Incomplete paired reference")


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new directory")
    verify()
    result, paths = summarize(read("frames"))
    check_reference(result, read("paired"))
    n = sum(r["n"] for r in paths)
    if n != 70272:
        raise ArithmeticError("Incomplete path table")
    verify()
    output.mkdir(mode=0o700)
    for name, rows in (("summary", result), ("paths", paths)):
        previous.baseline.prior.write_csv(output/f"{name}.csv", rows)
    print(f"{n} comparisons; {len(result)} summaries; {len(paths)} paths; 864 reference groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
