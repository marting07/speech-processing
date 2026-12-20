"""5.4: parameter-only LPC round trips and paired energy diagnostics."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_glottal as prior
from signal_lab import pitch, vocoder
from signal_lab.controlled_speech import FS, ONSET, SNR, conditions, stimuli
from signal_lab.lpc_synthesis import analyze, measure, reconstruct

CONTROLS = "c4e9df82220e35b044366cbf7586ad756e4fd6d4b8e9f1915169ea41e35c0286"
PROTOCOL = "3805b2a3906bfc4c59ed9500f61f9bd289efe2b2202ac398985f6e562359c37b"


def verify():
    prior.verify()
    digest = prior.prior.closure.digest
    manifest = ROOT/"docs/vocoder_controls_54.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/vocoder_protocol_54.md") != PROTOCOL:
        raise ValueError("Changed 5.4 controls or protocol")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def roundtrip(x):
    data = vocoder.encode(x)
    p = vocoder.unpack(data)
    result = vocoder.decode(data)
    second = vocoder.decode(data)
    for name in ("excitation", "raw", "output"):
        y = getattr(result, name)
        if (x.shape != y.shape or not np.isfinite(y).all() or not np.array_equal(y, getattr(second, name))
                or (not np.any(x) and np.any(y))):
            raise ArithmeticError("Invalid or non-deterministic synthesis")
    packet = analyze(x, FS)
    ref = reconstruct(packet)
    m = measure(x, packet, ref)
    if not (np.array_equal(packet.reflections, p.reflections) and m.max_reflection < 1
            and m.peak_error <= 1e-8 and m.boundary_error <= 1e-8
            and (m.reconstruction_db >= 140 if np.any(x) else m.peak_error == 0)):
        raise ArithmeticError("5.2 reference failed")
    return p, result, ref


def level_error(target, y):
    active = target > 0
    if not active.any():
        return None
    actual = vocoder.levels(y)[active]
    return float(np.mean(np.abs(20*np.log10(np.maximum(actual, 1e-8)/target[active]))))


def yin(x, start, mask):
    tracks = pitch.track(x[start:], FS, frame_ms=40, hop_ms=10)
    return tracks.centers[mask], tracks.hz[pitch.METHODS.index("YIN")][mask]


def evaluate(x, nominal=None):
    p, result, ref = roundtrip(x)
    dev = nominal is None
    start = 0 if dev else ONSET
    mask = prior.eligible(x[start:].astype(float), dev)
    centers, baseline = yin(ref, start, mask)
    _, estimate = yin(result.output, start, mask)
    if dev:
        _, goal = yin(x, start, mask)
    else:
        goal = nominal*(1.05-.1*centers*FS/(len(x)-start))
    voiced = p.hz > 0
    row = dict(windows=len(goal), ref_detected=np.isfinite(baseline).sum(),
               targets=np.isfinite(goal).sum(), output_detected=np.isfinite(estimate).sum(),
               hits=(np.abs(estimate-goal) <= .05*goal).sum(), blocks=len(voiced),
               silent=(p.rms == 0).sum(), periodic=voiced.sum(),
               raw_over=int(np.max(abs(result.raw)) > 1),
               output_over=int(np.max(abs(result.output)) > 1),
               raw_error=level_error(p.rms, result.raw),
               output_error=level_error(p.rms, result.output))
    if not dev:
        vowel = p.centers >= ONSET
        f0 = nominal*(1.05-.1*(p.centers[vowel]-ONSET)/(len(x)-ONSET))
        row.update(ref_hits=(np.abs(baseline-goal) <= .05*goal).sum(),
                   onset_blocks=(~vowel).sum(), false_voiced=voiced[~vowel].sum(),
                   vowel_blocks=vowel.sum(), true_voiced=voiced[vowel].sum(),
                   encoded_hits=(np.abs(p.hz[vowel]-f0) <= .05*f0).sum())
    return row


def summarize(label, groups, count):
    if set(groups) != set("aeiou") or any(len(g) != count for g in groups.values()):
        raise ValueError("Wrong panel composition")
    for vowel in ("all", *"aeiou"):
        cases = sum(groups.values(), []) if vowel == "all" else groups[vowel]
        summary = dict(panel=label, vowel=vowel, signals=len(cases))
        for key in cases[0]:
            if key.endswith("_error"):
                values = [r[key] for r in cases if r[key] is not None]
                summary["level_pairs"] = len(values)
                summary[key] = np.median(values) if values else None
            else:
                summary[key] = sum(r[key] for r in cases)
        yield summary


def reconcile(rows):
    with (ROOT/"docs/glottal_53.csv").open() as stream:
        controls = {(r["panel"], r["vowel"]): r for r in csv.DictReader(stream)
                    if r["source"] == "Residual"}
    for row in rows:
        ref = controls[row["panel"], row["vowel"]]
        for key, historical in (("signals", "signals"), ("windows", "windows"),
                                ("ref_detected", "detected"), ("ref_hits", "hits")):
            if str(row.get(key, "")) != ref[historical]:
                raise ArithmeticError("5.3 reference mismatch")


def run(output, include_dev=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    panels = {snr: defaultdict(list) for snr in SNR}
    for (c, snr, x), expected in zip(stimuli(), product(conditions(), SNR), strict=True):
        if (c, snr) != expected:
            raise ValueError("Changed synthetic panel")
        panels[snr][c.vowel].append(evaluate(x, c.pitch))
    rows = []
    for snr, groups in panels.items():
        rows.extend(summarize("clean" if snr is None else f"{snr}dB", groups, 48))
    print("720 synthetic round trips passed", flush=True)
    if include_dev:
        dev = defaultdict(list)
        for vowel, wave in prior.prior.recordings():
            dev[vowel].append(evaluate(wave))
        rows.extend(summarize("dev", dev, 20))
        print("100 development round trips passed", flush=True)
    verify()
    reconcile(rows)
    output.mkdir(mode=0o700)
    prior.prior.closure.human.write_csv(output/"vocoder_54.csv", rows)
    if not all(r["output_error"] < r["raw_error"] for r in rows if r["vowel"] == "all"):
        raise ArithmeticError("Level criterion failed; see aggregate results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-dev", action="store_true", help="Requires sealed 4.6.2 panel")
    run(**vars(parser.parse_args()))
