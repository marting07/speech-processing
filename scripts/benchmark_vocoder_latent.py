"""5.4.5: validate one-packet synthesis against frozen 011; publish aggregates only."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_vocoder_paths as paths
from scripts import benchmark_voicing_onset as onset
from scripts import benchmark_vocoder as baseline
from scripts.benchmark_lpc_synthesis import recordings
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import vocoder as v, vocoder_latent as latent, vocoder_paths as oracle
from signal_lab.controlled_speech import FS, ONSET, SNR, conditions, stimuli
from signal_lab.peak_protection import global_attenuation
from signal_lab.sources import _noise
from signal_lab.voicing_onset import encode_variants

CONTROLS = "baa16783b437fdbdac7ac2533abee202d20df4b715ca945495fd54342cebf83a"
PROTOCOL = "f32a504e211773e27280364a37ef698bed219cdff50d947c153132b55f63bbd9"


def verify():
    paths.verify()
    manifest = ROOT/"docs/vocoder_controls_545.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/vocoder_protocol_545.md") != PROTOCOL:
        raise ValueError("Changed 5.4.5 protocol or controls")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed control: {name}")


def check_packet(data, result, original, candidate):
    a, c = v.unpack(original), v.unpack(candidate)
    packet = latent.unpack(data)
    p = packet.audible
    if (len(data) != len(original) or a.length != p.length
            or not np.array_equal(a.reflections, p.reflections)
            or not np.array_equal(a.rms, p.rms)
            or not np.array_equal(a.hz, packet.phase_hz)
            or not np.array_equal(c.hz, p.hz)):
        raise ArithmeticError("LPH1 parameter mismatch")

    # 5.4.4 exposes raw and final paths, not their excitation.
    t = np.arange(a.length)
    slope, freq, _ = oracle.factors(a, t)
    _, divisor, mix = oracle.factors(c, t, freq)
    pulse = slope/(divisor*np.pi*np.sqrt(15/16))
    expected = np.interp(t, a.centers, a.rms)*(
        np.sqrt(mix)*pulse + np.sqrt(1-mix)*_noise(a.length, 540001))
    reference = oracle.paths(original, candidate)
    path = reference["011"]
    repeat = latent.decode(data)
    for field, truth in (("excitation", expected), ("raw", path.raw), ("output", path.output)):
        actual = getattr(result, field)
        if (not np.array_equal(actual, truth) or not np.isfinite(actual).all()
                or not np.array_equal(actual, getattr(repeat, field))):
            raise ArithmeticError(f"LPH1 replay failed: {field}")
    return a, p, reference["000"].output, reference["111"].output


def evaluate(x, nominal=None):
    data = latent.encode(x)
    result = latent.decode(data)
    packets = encode_variants(x)
    a, p, y0, yc = check_packet(data, result, packets["5.4"], packets["C"])
    y = result.output
    z = global_attenuation(y)
    peak, safe = float(np.max(abs(y))), float(np.max(abs(z)))
    if safe > 1 or not np.array_equal(z, y/max(1., peak)):
        raise ArithmeticError("Invalid protection")
    dev = nominal is None
    start = 0 if dev else ONSET
    mask = baseline.prior.eligible(x[start:].astype(float), dev)
    centers, hz = baseline.yin(y, start, mask)
    goal = (baseline.yin(x, start, mask)[1] if dev
            else nominal*(1.05-.1*centers*FS/(len(x)-start)))

    def hits(signal):
        detected = hz if np.array_equal(signal, y) else baseline.yin(signal, start, mask)[1]
        return abs(detected-goal) <= .05*goal

    base, trial, current, protected = map(hits, (y0, yc, y, z))
    over, b, c = peak > 1, bool(np.max(abs(y0)) > 1), bool(np.max(abs(yc)) > 1)
    veto = a.hz != p.hz
    scores = dict(targets=int(np.isfinite(goal).sum()), c_lost=int((base & ~trial).sum()),
                  c_gained=int((~base & trial).sum()), **paths.compare_hits(base, trial, current),
                  over=int(over), new_vs_base=int(over and not b), cleared_vs_base=int(b and not over),
                  new_vs_c=int(over and not c), cleared_vs_c=int(c and not over),
                  retained_new_c=int(over and c and not b), novel=int(over and not (b or c)))
    metrics = dict(samples=len(x), blocks=len(p.hz), vetoes=int(veto.sum()), modified=int(veto.any()),
                   packet_bytes=len(data), extra_bytes=len(data)-len(packets["5.4"]),
                   protected_over=int(safe > 1), protected_hits=int(protected.sum()),
                   lost=int((current & ~protected).sum()), gained=int((protected & ~current).sum()))
    peaks = dict(peak=peak, protected_peak=safe, attenuation_db=20*np.log10(max(1., peak)))
    levels = dict(error_db=baseline.level_error(p.rms, y),
                  protected_error_db=baseline.level_error(p.rms, z))
    attack = {} if dev else onset.onset_metrics(p, a, nominal)
    return scores, metrics, peaks, levels, attack


def reduce_rows(cases, index, op=sum):
    return {key: op([case[index][key] for case in cases]) for key in cases[0][index]}


def reconcile(rows, dev):
    with (ROOT/"docs/vocoder_paths_544.csv").open() as f:
        expected = [r for r in csv.DictReader(f) if r["path"] == "011"
                    and (dev or r["panel"] != "dev")]
    with (ROOT/"docs/vocoder_scores_543.csv").open() as f:
        decisions = {r["panel"]: r for r in csv.DictReader(f) if r["method"] == "C"}
    for row, ref in zip(rows, expected, strict=True):
        for k, value in ref.items():
            if k != "path" and str(row[k]) != value:
                raise ArithmeticError(f"011 mismatch: {ref['panel']}/{k}")
        for k in ("blocks", "modified", "vetoes"):
            if str(row[k]) != decisions[row["panel"]][k]:
                raise ArithmeticError(f"C mismatch: {row['panel']}/{k}")


def tables(panels, include_dev):
    results, attacks = [], []
    synthetic = sum((panels[label] for label in onset.PANELS), [])
    for panel, items in (*panels.items(), ("synthetic", synthetic)):
        cases = [case for _, case in items]
        row = dict(panel=panel, clips=len(cases), **reduce_rows(cases, 0),
                   **reduce_rows(cases, 1), **reduce_rows(cases, 2, max))
        row["bits_per_second"] = 8*row["packet_bytes"]*FS/row["samples"]
        row.update({"median_"+k: value for k, value in reduce_rows(cases, 3, np.median).items()})
        results.append(row)
        if panel != "dev":
            for kind in ("all", "frication", "burst"):
                group = [case for onset_type, case in items if kind == "all" or onset_type == kind]
                attacks.append(dict(panel=panel, method="C", clips=len(group), onset=kind,
                                    **reduce_rows(group, 4)))
    reconcile(results, include_dev)
    # Subset of 5.4.3: validate C only, never relabel LPH1 as a new attack detector.
    with (ROOT/"docs/vocoder_attacks_543.csv").open() as f:
        frozen = [r for r in csv.DictReader(f) if r["method"] == "C"]
    if [{k: str(v) for k, v in row.items()} for row in attacks] != frozen:
        raise ArithmeticError("Changed C attack decisions")
    return results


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
    print("Synthetic panel complete", flush=True)
    if include_dev:
        panels["dev"] = [(None, evaluate(x)) for _, x in recordings()]
        print("Development panel complete", flush=True)
    results = tables(panels, include_dev)
    verify()
    output.mkdir(mode=0o700)
    write_csv(output/"vocoder_latent_545.csv", results)
    print("Verified 011, C, peak protection and frozen controls")


def timing():
    """Separate non-reproducible clock measurements from the published CSV."""
    verify()
    times = defaultdict(list)
    codecs = (v, latent)
    for i, (_, _, x) in enumerate(stimuli()):
        if i % 10:
            continue
        packets = {codec: codec.encode(x) for codec in codecs}
        for codec in codecs:
            codec.decode(packets[codec])
        for repeat in range(3):
            order = codecs if (i//10 + repeat) % 2 == 0 else codecs[::-1]
            for codec in order:
                start = perf_counter_ns()
                data = codec.encode(x)
                middle = perf_counter_ns()
                codec.decode(data)
                end = perf_counter_ns()
                times[codec, "encode"].append((middle-start)/1e6)
                times[codec, "decode"].append((end-middle)/1e6)
    verify()
    for (codec, operation), values in times.items():
        print(codec.MAGIC.decode(), operation, len(values), f"{np.median(values):.4f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--include-dev", action="store_true", help="Requires sealed 4.6.2 panel")
    parser.add_argument("--timing", action="store_true", help="Only benchmark synthetic codec time")
    args = parser.parse_args()
    if args.timing:
        if args.output or args.include_dev:
            parser.error("Use --timing on its own")
        timing()
    elif args.output:
        run(args.output, args.include_dev)
    else:
        parser.error("Provide a new output directory or --timing")
