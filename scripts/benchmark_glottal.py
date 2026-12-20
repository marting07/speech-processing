"""5.3: paired excitation tests. No recordings or per-clip results are written."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_lpc_synthesis as prior
from signal_lab import glottal, pitch
from signal_lab.controlled_speech import FS, ONSET, SNR, conditions, stimuli
from signal_lab.lpc_synthesis import analyze, measure

NAMES = (glottal.REFERENCE, *glottal.SYNTHETIC)
CONTROLS = "39981504d82ba42e46823258a5f9878a063836312ae504bb3e47ae7f760d3764"
PROTOCOL = "a051de828c15a4c213c3a3a3dfb7358d6431a28f77aac24ac85dc2044e09a233"


def verify():
    prior.closure.verify()
    digest = prior.closure.digest
    manifest = ROOT/"docs/glottal_controls_53.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/glottal_protocol_53.md") != PROTOCOL:
        raise ValueError("Changed 5.3 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def eligible(x, dev):
    frames = np.lib.stride_tricks.sliding_window_view(x, 320)[::80]
    energy = np.mean(frames**2, axis=1)
    if not dev:
        return np.ones(len(energy), dtype=bool)
    return (energy > 0) & (energy >= 1e-4*energy.max())


def evaluate(x, seed, nominal=None):
    dev = nominal is None
    start = 0 if dev else ONSET
    f0, end = (150., 150.) if dev else (1.05*nominal, .95*nominal)
    packet = analyze(x, FS)
    versions = glottal.render(packet, FS, f0, end, start=start, seed=seed)
    ref = versions[glottal.REFERENCE]
    m = measure(x, packet, ref.output)
    if not (m.max_reflection < 1 and m.peak_error <= 1e-8 and m.boundary_error <= 1e-8
            and (m.reconstruction_db >= 140 if np.any(x) else m.peak_error == 0)):
        raise ArithmeticError("5.2 reference failed")
    region = x[start:].astype(float)
    mask = eligible(region, dev)
    target = packet.residual[start:]
    power = target @ target
    result = {}
    for name, v in versions.items():
        if (v.output.shape != x.shape or v.excitation.shape != x.shape
                or not np.isfinite(v.output).all() or not np.isfinite(v.excitation).all()
                or not np.array_equal(v.excitation[:start], packet.residual[:start])
                or not np.array_equal(v.output[:start], ref.output[:start])):
            raise ArithmeticError("Invalid shape, prefix or samples")
        e, y = v.excitation[start:], v.output[start:]
        mismatch = abs(e @ e - power)/power if power else (0. if not np.any(e) else np.inf)
        if not mismatch <= 1e-10 or (power and not np.any(y)):
            raise ArithmeticError("Replacement energy failed")
        tracks = pitch.track(y, FS, frame_ms=40, hop_ms=10)
        hz = tracks.hz[pitch.METHODS.index("YIN")][mask]
        goal = f0 + (end-f0)*tracks.centers[mask]*FS/len(y)
        score = not (dev and name == glottal.REFERENCE)
        change = 10*np.log10((y @ y)/(region @ region)) if np.any(region) and np.any(y) else None
        result[name] = dict(error=mismatch, peak=np.max(np.abs(v.output)), db=change,
                            windows=len(hz), found=np.isfinite(hz).sum(),
                            hits=(abs(hz-goal) <= .05*goal).sum() if score else None)
    return result


def summarize(label, groups, count):
    if set(groups) != set("aeiou") or any(len(g) != count for g in groups.values()):
        raise ValueError("Wrong panel composition")
    for vowel in ("all", *"aeiou"):
        cases = sum(groups.values(), []) if vowel == "all" else groups[vowel]
        for name in NAMES:
            rows = [case[name] for case in cases]
            changes = [r["db"] for r in rows if r["db"] is not None]
            hits = None if rows[0]["hits"] is None else sum(r["hits"] for r in rows)
            yield dict(panel=label, vowel=vowel, source=name, signals=len(rows),
                       windows=sum(r["windows"] for r in rows), detected=sum(r["found"] for r in rows),
                       hits=hits, rms_pairs=len(changes),
                       median_rms_db=np.median(changes) if changes else None,
                       over_full_scale=sum(r["peak"] > 1 for r in rows),
                       max_peak=max(r["peak"] for r in rows),
                       max_energy_error=max(r["error"] for r in rows))


def run(output, include_dev=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    panels = {snr: defaultdict(list) for snr in SNR}
    for i, ((c, snr, x), expected) in enumerate(zip(stimuli(), product(conditions(), SNR), strict=True)):
        if (c, snr) != expected:
            raise ValueError("Changed stimulus order")
        panels[snr][c.vowel].append(evaluate(x, 530001+i//len(SNR), c.pitch))
    rows = []
    for snr, groups in panels.items():
        rows.extend(summarize("clean" if snr is None else f"{snr}dB", groups, 48))
    print("720 synthetic controls passed", flush=True)
    if include_dev:
        dev = defaultdict(list)
        for i, (vowel, wave) in enumerate(prior.recordings()):
            dev[vowel].append(evaluate(wave, 540001+i))
        rows.extend(summarize("dev", dev, 20))
        print("100 development controls passed", flush=True)
    verify()
    output.mkdir(mode=0o700)
    prior.closure.human.write_csv(output/"glottal_53.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-dev", action="store_true", help="Requires sealed 4.6.2 panel")
    run(**vars(parser.parse_args()))
