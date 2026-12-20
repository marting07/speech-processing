"""5.4.2: paired offline protection, leaving the frozen vocoder untouched."""
import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_vocoder as previous
from scripts import benchmark_vocoder as baseline
from scripts.benchmark_lpc_synthesis import recordings
from scripts.validate_uno_b import write_csv
from signal_lab import vocoder, vocoder_audit as audit
from signal_lab.controlled_speech import FS, ONSET, SNR, conditions, stimuli
from signal_lab.peak_protection import global_attenuation, local_limiting

CONTROLS = "11dde46f7ded50bf94add0393fa904be445ba572872ee8477533f737876c9dd8"
PROTOCOL = "78012adaf6178eb45f1303950d195c2eeebc7b586cda819eab4db0959cf4f51f"
METHODS = ("5.4", "global", "local")
EPS = 1e-8


def verify():
    previous.verify()
    manifest = ROOT/"docs/vocoder_controls_542.sha256"
    if (previous.digest(manifest) != CONTROLS or
            previous.digest(ROOT/"docs/vocoder_protocol_542.md") != PROTOCOL):
        raise ValueError("Changed 5.4.2 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if previous.digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def reconcile(name, rows, include_dev):
    with (ROOT/"docs"/f"vocoder_{name}_541.csv").open() as f:
        expected = [r for r in csv.DictReader(f) if include_dev or r["panel"] != "dev"]
    for row, ref in zip(rows, expected, strict=True):
        if row.keys() != ref.keys():
            raise ValueError("Changed 5.4.1 schema")
        for key, value in row.items():
            if isinstance(value, (float, np.floating)):
                ok = np.isclose(value, float(ref[key]), rtol=0., atol=1e-10)
            else:
                ok = ("" if value is None else str(value)) == ref[key]
            if not ok:
                raise ArithmeticError(f"5.4.1 mismatch: {name}/{key}")


def check(y, z):
    if (z.shape != y.shape or not np.isfinite(z).all() or np.max(abs(z)) > 1.
            or np.any(abs(z) > abs(y)) or np.any(np.signbit(z) != np.signbit(y))
            or (np.max(abs(y)) <= 1. and not np.array_equal(z, y))):
        raise ArithmeticError("Protection invariant failed")


def pitch_metrics(hz, before, goal):
    valid = np.isfinite(hz) & np.isfinite(before)
    shifts = np.abs(1200*np.log2(hz[valid]/before[valid]))
    old = np.abs(before-goal) <= .05*goal
    new = np.abs(hz-goal) <= .05*goal
    return dict(windows=len(goal), targets=np.isfinite(goal).sum(), hits=new.sum(),
                gained=(new & ~old).sum(), lost=(old & ~new).sum(),
                detection_changes=np.count_nonzero(np.isfinite(hz) != np.isfinite(before)),
                paired=valid.sum(), max_cents=shifts.max(initial=0.))


def transitions(x, p, decoded, y, reference):
    stats = audit.transition_diagnostics(x, p, replace(decoded, output=y))
    labels = audit.states(p)
    pairs = np.char.add(labels[:-1], labels[1:])

    def change(signal):
        return np.diff(20*np.log10(np.maximum(vocoder.levels(signal), 1e-8)))

    delta = abs(change(y)-change(decoded.output))
    result = {}
    for pair, (_, jump, _, error) in stats.items():
        active = (pairs == pair) & (p.rms[:-1] > 0) & (p.rms[1:] > 0)
        worse = error > reference[pair][3]+EPS
        result[pair] = (jump, error, delta[active], worse)
    return result


def evaluate(x, nominal):
    # Replay historical counts independently of the comparison.
    frozen = baseline.evaluate(x, nominal)
    data = vocoder.encode(x)
    p, decoded = vocoder.unpack(data), vocoder.decode(data)
    y = decoded.output
    y.flags.writeable = False
    peaks = audit.peak_diagnostics(x, p, decoded)
    reference = audit.transition_diagnostics(x, p, decoded)
    dev = nominal is None
    start = 0 if dev else ONSET
    mask = baseline.prior.eligible(x[start:].astype(float), dev)
    t, before = baseline.yin(y, start, mask)
    goal = (baseline.yin(x, start, mask)[1] if dev
            else nominal*(1.05-.1*t*FS/(len(x)-start)))
    levels = baseline.level_error(p.rms, y)
    if levels is None:
        raise ValueError("Expected active clips in both panels")
    variants = {}
    for method, z in zip(METHODS, (y, global_attenuation(y), local_limiting(y)), strict=True):
        if method != "5.4":
            check(y, z)
        unchanged = np.array_equal(y, z)
        hz = before if unchanged else baseline.yin(z, start, mask)[1]
        metrics = pitch_metrics(hz, before, goal)
        err = baseline.level_error(p.rms, z)
        excess = np.abs(z) > 1
        metrics.update(samples=len(z), changed=np.count_nonzero(y != z),
                       exceeded=excess.sum(), runs=len(audit.runs(excess)), peak=np.max(abs(z)),
                       drop=10*np.log10((y @ y)/(z @ z)), error=err, penalty=err-levels)
        if method == "5.4" and (metrics["hits"] != frozen["hits"] or
                                metrics["targets"] != frozen["targets"] or
                                bool(metrics["exceeded"]) != frozen["output_over"] or
                                abs(err-frozen["output_error"]) > 1e-10):
            raise ArithmeticError("Different reference for paired metrics")
        variants[method] = metrics, transitions(x, p, decoded, z, reference)
    return frozen, peaks, reference, variants


def summary(panel, subset, method, cases):
    rows = [case[3][method][0] for case in cases]
    result = dict(panel=panel, subset=subset, method=method, clips=len(rows),
                  affected=sum(r["changed"] > 0 for r in rows),
                  over=sum(r["exceeded"] > 0 for r in rows))
    for key in ("samples", "changed", "exceeded", "runs", "windows", "targets", "hits",
                "gained", "lost", "detection_changes", "paired"):
        result[key] = sum(r[key] for r in rows)
    result.update(peak=max(r["peak"] for r in rows),
                  max_cents=max(r["max_cents"] for r in rows) if result["paired"] else None,
                  median_drop_db=np.median([r["drop"] for r in rows]),
                  max_drop_db=max(r["drop"] for r in rows),
                  median_error_db=np.median([r["error"] for r in rows]),
                  worst_delta_db=max(r["penalty"] for r in rows),
                  better=sum(r["penalty"] < -EPS for r in rows),
                  worse=sum(r["penalty"] > EPS for r in rows))
    return result


def boundaries(panel, subset, method, cases):
    def pct(x, q):
        return np.percentile(x, q) if len(x) else None

    for pair in audit.PAIRS:
        groups = [case[3][method][1][pair] for case in cases]
        jump, error, delta, worse = (np.concatenate(a) for a in zip(*groups, strict=True))
        yield dict(panel=panel, subset=subset, method=method, pair=pair,
                   boundaries=len(jump), active=len(error), jump_p95=pct(jump, 95),
                   error_p50_db=pct(error, 50), error_p95_db=pct(error, 95),
                   max_change_db=delta.max() if len(delta) else None,
                   changed=np.sum(delta > EPS), worse=worse.sum())


def tables(panels, include_dev):
    historical, peaks, switches = [], [], []
    groups = {}
    for panel, vowels in panels.items():
        rows = {v: [c[0] for c in cases] for v, cases in vowels.items()}
        historical.extend(baseline.summarize(panel, rows, 20 if panel == "dev" else 48))
        groups[panel] = sum(vowels.values(), [])
    previous.reconcile(historical, include_dev)
    groups["synthetic"] = sum((g for k, g in groups.items() if k != "dev"), [])
    for panel, cases in groups.items():
        peaks.append(previous.summarize_peaks(panel, [c[1] for c in cases]))
        switches.extend(previous.summarize_transitions(panel, [c[2] for c in cases]))
    reconcile("peaks", peaks, include_dev)
    reconcile("transitions", switches, include_dev)
    if include_dev:
        groups["combined"] = groups["synthetic"]+groups["dev"]

    scores, details = [], []
    for panel, group in groups.items():
        for subset, cases in (("all", group), ("over", [c for c in group if c[1]["exceeded"]])):
            if not cases:
                continue
            for method in METHODS:
                row = summary(panel, subset, method, cases)
                pairs = list(boundaries(panel, subset, method, cases))
                row["max_change_db"] = max(r["max_change_db"] or 0. for r in pairs)
                row["preserved"] = int(not row["lost"] and not row["detection_changes"]
                                       and row["max_change_db"] <= EPS)
                scores.append(row)
                details.extend(pairs)
    return scores, details


def run(output, include_dev=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    panels = {key: defaultdict(list) for key in ("clean", "20dB", "10dB")}
    for (c, snr, x), expected in zip(stimuli(), product(conditions(), SNR), strict=True):
        if (c, snr) != expected:
            raise ValueError("Changed synthetic order")
        panels["clean" if snr is None else f"{snr}dB"][c.vowel].append(evaluate(x, c.pitch))
    print("720 synthetic cases compared", flush=True)
    if include_dev:
        panels["dev"] = defaultdict(list)
        for vowel, x in recordings():
            panels["dev"][vowel].append(evaluate(x, None))
        print("100 development cases compared", flush=True)
    scores, details = tables(panels, include_dev)
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"vocoder_protection_542.csv", scores)
    write_csv(output/"vocoder_boundaries_542.csv", details)
    print("Historical controls verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-dev", action="store_true", help="Requires sealed 4.6.2 panel")
    run(**vars(parser.parse_args()))
