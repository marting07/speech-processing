"""5.4.4: compare frozen 5.4 and C against paired diagnostic reconstructions."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_voicing_onset as prior
from scripts.benchmark_lpc_synthesis import recordings
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import vocoder
from signal_lab.controlled_speech import FS, ONSET, SNR, conditions, stimuli
from signal_lab.vocoder_paths import METHODS, paths
from signal_lab.voicing_onset import encode_variants, starts

CONTROLS = "79f970072269e21bcf291cb8a997fda641e76075b58340607d9fbc587691fb44"
PROTOCOL = "1d455e59324ddf9523d4afea24a1b7727bf56b375cdd0b00cd8916838d195bf2"
ENDS = {"5.4": "000", "C": "111"}


def verify():
    prior.verify()
    manifest = ROOT/"docs/vocoder_controls_544.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/vocoder_protocol_544.md") != PROTOCOL:
        raise ValueError("Changed 5.4.4 controls or protocol")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def compare_hits(base, trial, current):
    lost = base & ~trial
    gained = ~base & trial
    return dict(hits=int(current.sum()), recovered=int((lost & current).sum()),
                kept_gains=int((gained & current).sum()),
                regressions=int((base & trial & ~current).sum()),
                extra=int((~base & ~trial & current).sum()))


def timing(centers, vetoes, base, trial, hz0, hz1):
    result = Counter()
    for j in np.flatnonzero(base != trial):
        distance = np.min(np.abs(vetoes-centers[j]))
        band = "0_20" if distance <= .020 else "20_50" if distance <= .050 else "over_50"
        direction, miss = ("loss", hz1[j]) if base[j] else ("gain", hz0[j])
        result[direction, band, "frequency" if np.isfinite(miss) else "missing"] += 1
    return result


def evaluate(x, nominal=None):
    packets = encode_variants(x)
    ref, c = (vocoder.unpack(packets[m]) for m in ENDS)
    proposed = starts(ref.hz)
    removed = c.hz != ref.hz
    if np.any(removed & ~proposed):
        raise ArithmeticError("Unexpected veto position")
    signals = paths(packets["5.4"], packets["C"])
    dev = nominal is None
    start = 0 if dev else ONSET
    mask = prior.baseline.prior.eligible(x[start:].astype(float), dev)
    outputs, detected, over = {}, {}, {}
    for key, path in signals.items():
        identity = id(path.output)
        if identity not in outputs:
            centers, hz = prior.baseline.yin(path.output, start, mask)
            outputs[identity] = hz
        detected[key] = outputs[identity]
        over[key] = bool(np.max(abs(path.output)) > 1)
    goal = (prior.baseline.yin(x, start, mask)[1] if dev
            else nominal*(1.05-.1*centers*FS/(len(x)-start)))
    hits = {k: abs(hz-goal) <= .05*goal for k, hz in detected.items()}
    base, trial = hits["000"], hits["111"]
    a, b = over["000"], over["111"]
    time = timing(centers+start/FS, ref.centers[removed]/FS, base, trial,
                  detected["000"], detected["111"])
    frozen, attacks = {}, {}
    for method, key in ENDS.items():
        p = vocoder.unpack(packets[method])
        frozen[method] = dict(blocks=len(p.hz), proposals=int(proposed.sum()),
                              vetoes=int((ref.hz != p.hz).sum()),
                              modified=int(packets[method] != packets["5.4"]),
                              windows=len(goal), targets=int(np.isfinite(goal).sum()),
                              hits=int(hits[key].sum()), gained=int((hits[key] & ~base).sum()),
                              lost=int((~hits[key] & base).sum()), over=int(over[key]),
                              new_over=int(over[key] and not a), fixed_over=int(not over[key] and a),
                              error=prior.baseline.level_error(p.rms, signals[key].output))
        if not dev:
            attacks[method] = prior.onset_metrics(p, ref, nominal)
    scores, peak = {}, {}
    for key, path in signals.items():
        high = over[key]
        scores[key] = dict(compare_hits(base, trial, hits[key]), over=int(high),
                           new_vs_base=int(high and not a), cleared_vs_base=int(a and not high),
                           new_vs_c=int(high and not b), cleared_vs_c=int(b and not high),
                           retained_new_c=int(high and b and not a),
                           novel=int(high and not (a or b)))
        if b and not a:
            j = int(np.argmax(abs(signals["111"].output)))
            peak[key] = dict(peak=float(np.max(abs(path.output))),
                             at_c_peak=abs(path.output[j]), raw_at_c=abs(path.raw[j]),
                             gain_at_c=path.gain[j])
    return frozen, attacks, scores, time, peak


def aggregate(cases, slot, method):
    rows = [case[slot][method] for case in cases]
    result = {}
    for field in rows[0]:
        values = [r[field] for r in rows]
        if field == "error":
            result["median_error_db"] = np.median(values)
        else:
            result[field] = sum(values)
    return result


def reconcile(name, rows, include_dev):
    with (ROOT/"docs"/f"vocoder_{name}_543.csv").open() as f:
        expected = [r for r in csv.DictReader(f) if r["method"] in ENDS
                    and (include_dev or r["panel"] != "dev")]
    for actual, ref in zip(rows, expected, strict=True):
        if actual.keys() != ref.keys():
            raise ValueError("Changed 5.4.3 schema")
        for key, value in actual.items():
            ok = (np.isclose(value, float(ref[key]), atol=1e-10, rtol=0.)
                  if key == "median_error_db" else str(value) == ref[key])
            if not ok:
                raise ArithmeticError(f"5.4.3 mismatch: {name}/{key}")


def tables(panels, include_dev):
    scores, times, peaks, controls, attacks = [], [], [], [], []
    synthetic = sum((panels[label] for label in prior.PANELS), [])
    for panel, items in (*panels.items(), ("synthetic", synthetic)):
        cases = [case for _, case in items]
        for method in ENDS:
            controls.append(dict(panel=panel, method=method, clips=len(cases),
                                 **aggregate(cases, 0, method)))
        if panel != "dev":
            for kind in ("all", "frication", "burst"):
                group = [case for onset, case in items if kind == "all" or onset == kind]
                for method in ENDS:
                    attacks.append(dict(panel=panel, method=method, clips=len(group),
                                        onset=kind, **aggregate(group, 1, method)))
        trial = controls[-1]
        counts = Counter()
        for case in cases:
            counts.update(case[3])
        for direction, band in product(("loss", "gain"), ("0_20", "20_50", "over_50")):
            times.append(dict(panel=panel, direction=direction, distance_ms=band,
                              missing=counts[direction, band, "missing"],
                              frequency=counts[direction, band, "frequency"]))
        for key in METHODS:
            totals = aggregate(cases, 2, key)
            scores.append(dict(panel=panel, path=key, clips=len(cases), targets=trial["targets"],
                               c_lost=trial["lost"], c_gained=trial["gained"], **totals))
            affected = [case[4][key] for case in cases if case[4]]
            if affected and panel != "synthetic":
                peaks.append(dict(panel=panel, path=key, clips=len(affected),
                                  **{k: max(r[k] for r in affected) for k in affected[0]}))
    reconcile("scores", controls, include_dev)
    reconcile("attacks", attacks, include_dev)
    return {"paths": scores, "timing": times, "peaks": peaks}


def run(output, include_dev=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    panels = defaultdict(list)
    for (c, snr, x), expected in zip(stimuli(), product(conditions(), SNR), strict=True):
        if (c, snr) != expected:
            raise ValueError("Changed synthetic panel")
        label = "clean" if snr is None else f"{snr}dB"
        panels[label].append((c.onset, evaluate(x, c.pitch)))
    print("720 synthetic cases audited", flush=True)
    if include_dev:
        panels["dev"] = [(None, evaluate(x)) for _, x in recordings()]
        print("100 development cases audited", flush=True)
    results = tables(panels, include_dev)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results.items():
        write_csv(output/f"vocoder_{name}_544.csv", rows)
    print("Frozen controls verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-dev", action="store_true", help="Requires sealed 4.6.2 panel")
    run(**vars(parser.parse_args()))
