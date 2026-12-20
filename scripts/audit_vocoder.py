"""5.4.1: reproduce 5.4 and publish aggregate diagnostics only."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_vocoder as baseline
from scripts.validate_formant_closure import digest, human
from signal_lab import vocoder, vocoder_audit as audit
from signal_lab.controlled_speech import ONSET, SNR, conditions, stimuli

CONTROLS = "8729a970ee7b66db767331cf2035f9979b2b5ce49fecf7b69f8f76ab72a9eeeb"
PROTOCOL = "1c94ab01d3ec8f636cdd3bb099fb1ccb63d592249be7e42abe66533d06d9127c"


def verify():
    baseline.verify()
    manifest = ROOT/"docs/vocoder_controls_541.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/vocoder_protocol_541.md") != PROTOCOL:
        raise ValueError("Changed 5.4.1 controls or protocol")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen control: {name}")


def reconcile(rows, include_dev):
    baseline.reconcile(rows)
    with (ROOT/"docs/vocoder_54.csv").open() as stream:
        expected = [r for r in csv.DictReader(stream) if include_dev or r["panel"] != "dev"]
    for actual, ref in zip(rows, expected, strict=True):
        for key, value in ref.items():
            if key.endswith("_error"):
                same = np.isclose(actual[key], float(value), rtol=0., atol=1e-10)
            else:
                same = str(actual.get(key, "")) == value
            if not same:
                raise ArithmeticError(f"5.4 reference mismatch: {key}")


def summarize_peaks(label, cases):
    over = [c for c in cases if c["exceeded"]]
    def median(key):
        return np.median([c[key] for c in over]) if over else None

    return dict(panel=label, clips=len(cases), input_over=sum(c["input_over"] for c in cases),
                output_over=len(over), both=sum(c["input_over"] for c in over),
                samples=sum(c["samples"] for c in cases), exceeded=sum(c["exceeded"] for c in cases),
                runs=sum(c["runs"] for c in cases), longest=max(c["longest"] for c in cases),
                peak=max(c["peak"] for c in cases), near_switch=sum(c["near"] for c in over),
                peak_v=sum(c["state"] == "V" for c in over),
                peak_u=sum(c["state"] == "U" for c in over),
                peak_s=sum(c["state"] == "S" for c in over),
                own_removed=sum(not c["own_over"] for c in over),
                own_persist=sum(c["own_over"] for c in over),
                own_new=sum(c["own_over"] and not c["exceeded"] for c in cases),
                own_sample_removed=sum(c["own_at_peak"] <= 1 for c in over),
                median_target=median("target"), median_crest=median("crest"),
                median_own_at_peak=median("own_at_peak"), median_uplift=median("uplift"),
                silent=sum(c["silent"] for c in cases),
                silent_nonzero=sum(c["silent_nonzero"] for c in cases))


def summarize_transitions(label, cases):
    def percentile(a, q):
        return float(np.percentile(a, q)) if len(a) else None

    for pair in audit.PAIRS:
        groups = [c[pair] for c in cases]
        before, after, raw, corrected = (np.concatenate(a) for a in zip(*groups, strict=True))
        yield dict(panel=label, pair=pair, clips=sum(bool(len(g[0])) for g in groups),
                   boundaries=len(before), active=len(raw),
                   input_jump_p95=percentile(before, 95), output_jump_p95=percentile(after, 95),
                   raw_mae_p50_db=percentile(raw, 50), raw_mae_p95_db=percentile(raw, 95),
                   output_mae_p50_db=percentile(corrected, 50),
                   output_mae_p95_db=percentile(corrected, 95))


def summarize_attacks(label, attacks):
    for kind in ("all", "frication", "burst"):
        group = [row for onset, row in attacks if kind == "all" or onset == kind]
        old, counter, missed = (np.stack(a) for a in zip(*group, strict=True))
        lengths = np.concatenate([audit.runs(a) for a in old])
        for index in (None, *range(old.shape[1])):
            whole = index is None
            a, b = (old, counter) if whole else (old[:, index:index+1], counter[:, index:index+1])
            yield dict(panel=label, onset=kind, block="all" if whole else index+1,
                       clips=len(old), blocks=a.size, affected=a.any(axis=1).sum(),
                       activations=a.sum(), suppressed=(a & ~b).sum(),
                       retained=(a & b).sum(), new=(~a & b).sum(),
                       runs=len(lengths) if whole else None,
                       longest=lengths.max(initial=0) if whole else None,
                       missed_first=missed[:, 0].sum() if whole else None,
                       missed_second=missed[:, 1].sum() if whole else None)


class Panel:
    def __init__(self):
        self.rows = defaultdict(list)
        self.peaks = []
        self.transitions = []
        self.attacks = []

    def add(self, x, vowel, condition=None, clean=None):
        # Independent replay keeps the historical benchmark untouched.
        ref = baseline.evaluate(x, condition.pitch if condition else None)
        data = vocoder.encode(x)
        p, result = vocoder.unpack(data), vocoder.decode(data)
        peaks = audit.peak_diagnostics(x, p, result)
        transitions = audit.transition_diagnostics(x, p, result)
        if (bool(peaks["exceeded"]) != ref["output_over"] or peaks["silent"] != ref["silent"]
                or sum(len(group[0]) for group in transitions.values()) != ref["blocks"]-1):
            raise ArithmeticError("Clip accounting mismatch")
        if condition:
            attack = audit.attack_diagnostics(x, clean, p, ONSET)
            if attack[0].sum() != ref["false_voiced"]:
                raise ArithmeticError("Attack accounting mismatch")
            self.attacks.append((condition.onset, attack))
        self.rows[vowel].append(ref)
        self.peaks.append(peaks)
        self.transitions.append(transitions)


def run(output, include_dev=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    panels = {"clean": Panel(), "20dB": Panel(), "10dB": Panel()}
    for (c, snr, x), expected in zip(stimuli(), product(conditions(), SNR), strict=True):
        if (c, snr) != expected:
            raise ValueError("Changed synthetic panel")
        if snr is None:
            clean = x
        panels["clean" if snr is None else f"{snr}dB"].add(x, c.vowel, c, clean)
    print("720 synthetic cases audited", flush=True)
    if include_dev:
        panels["dev"] = Panel()
        for vowel, x in baseline.prior.prior.recordings():
            panels["dev"].add(x, vowel)
        print("100 development cases audited", flush=True)
    rows, peaks, transitions, attacks = [], [], [], []
    combined = Panel()
    for label, panel in panels.items():
        rows.extend(baseline.summarize(label, panel.rows, 20 if label == "dev" else 48))
        if label != "dev":
            combined.peaks.extend(panel.peaks)
            combined.transitions.extend(panel.transitions)
            combined.attacks.extend(panel.attacks)
    verify()
    reconcile(rows, include_dev)
    for label, panel in (*panels.items(), ("synthetic", combined)):
        peaks.append(summarize_peaks(label, panel.peaks))
        transitions.extend(summarize_transitions(label, panel.transitions))
        if panel.attacks:
            attacks.extend(summarize_attacks(label, panel.attacks))
    output.mkdir(mode=0o700)
    for name, table in (("peaks", peaks), ("transitions", transitions), ("attacks", attacks)):
        human.write_csv(output/f"vocoder_{name}_541.csv", table)
    print(f"Verified {len(rows)} historical rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-dev", action="store_true", help="Requires sealed 4.6.2 panel")
    run(**vars(parser.parse_args()))
