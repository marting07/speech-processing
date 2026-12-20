"""5.5: deterministic, synthetic-only comparison. No audio or packet exports."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from scripts import benchmark_vocoder_latent as prior
from scripts.benchmark_vocoder import level_error, yin
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import cepstral, lpc_synthesis, vocoder
from signal_lab.controlled_speech import FS, ONSET, SNR, conditions, stimuli

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "a68c713c22a23fecad9ffac087ac539310548ba5f24f4b714f06e4117bb7b0e4"
CONTROLS = "89b5bd78c48f18865e8317203ee56c9b2b35c872d9d6c0f2015693309ff2c33d"
ROUTES = ("LPC52", "full_phase", "CEP1")


def verify():
    prior.verify()
    manifest = ROOT/"docs/cepstral_controls_55.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/cepstral_protocol_55.md") != PROTOCOL:
        raise ValueError("Changed 5.5 controls or protocol")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def evaluate(x, nominal):
    comparison = cepstral.compare(x)
    if not np.array_equal(comparison.synthetic, cepstral.decode(comparison.packet)):
        raise ArithmeticError("Non-deterministic decoding")
    bank = lpc_synthesis.analyze(x, FS)
    target = vocoder.levels(x)
    target[target < 1e-6] = 0.
    outputs = (comparison.lpc, comparison.control, comparison.synthetic)
    for name, y in zip(ROUTES, outputs, strict=True):
        if x.shape != y.shape or not np.isfinite(y).all() or (not x.any() and y.any()):
            raise ArithmeticError(f"Invalid {name} synthesis")
        m = lpc_synthesis.measure(x, bank, y)
        if name != "CEP1" and not (
                m.max_reflection < 1 and m.peak_error <= 1e-8 and m.boundary_error <= 1e-8
                and (not x.any() or m.reconstruction_db >= 140)):
            raise ArithmeticError(f"{name} reconstruction failed")
        centers, hz = yin(y, ONSET, slice(None))
        goal = nominal * (1.05 - .1*centers*FS/(len(x)-ONSET))
        hits = np.count_nonzero(abs(hz - goal) <= .05*goal)
        yield name, dict(rms=m.rms_error, peak=m.peak_error, jump=m.boundary_error,
                         ser=m.reconstruction_db, level=level_error(target, y),
                         over=int(np.max(abs(y)) > 1), hits=int(hits), windows=len(goal))


def summarize(groups):
    for snr, name in product(SNR, ROUTES):
        panel = "clean" if snr is None else f"{snr}dB"
        for vowel in ("all", *"aeiou"):
            cases = [row for v in ("aeiou" if vowel == "all" else vowel)
                     for row in groups[snr, name, v]]
            if len(cases) != (240 if vowel == "all" else 48):
                raise ValueError("Wrong panel composition")
            row = dict(panel=panel, method=name, vowel=vowel, signals=len(cases))
            for key, op in (("rms", np.median), ("peak", max), ("jump", max),
                            ("ser", min), ("level", np.median)):
                row[key] = format(op([case[key] for case in cases]), ".10g")
            for key in ("over", "hits", "windows"):
                row[key] = sum(case[key] for case in cases)
            yield row


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    groups = defaultdict(list)
    for (condition, snr, x), expected in zip(stimuli(), product(conditions(), SNR), strict=True):
        if (condition, snr) != expected:
            raise ValueError("Changed synthetic panel")
        for name, row in evaluate(x, condition.pitch):
            groups[snr, name, condition.vowel].append(row)
    results = list(summarize(groups))
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"cepstral_55.csv", results)
    print("720 signals, three routes, frozen controls verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
