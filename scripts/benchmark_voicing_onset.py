"""5.4.3: paired evaluation of voiced onset gates, without private outputs."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_vocoder, benchmark_peak_protection as previous
from scripts import benchmark_vocoder as baseline
from scripts.benchmark_lpc_synthesis import recordings
from scripts.validate_formant_closure import digest
from scripts.validate_uno_b import write_csv
from signal_lab import vocoder
from signal_lab.controlled_speech import FS, ONSET, SNR, conditions, stimuli
from signal_lab.voicing_onset import METHODS, encode_variants, starts

CONTROLS = "1c68d54b2a6810c6e405db29380b3243753c6ebcae9b7b54cb94d8e1f3278537"
PROTOCOL = "11df73faceea98d61acb0b69dcdc32a4897a4c4724bd9ac41473f1abedffc1bb"
CUT = ONSET//vocoder.HOP
PANELS = ("clean", "20dB", "10dB")


def verify():
    previous.verify()
    manifest = ROOT/"docs/vocoder_controls_543.sha256"
    if digest(manifest) != CONTROLS or digest(ROOT/"docs/vocoder_protocol_543.md") != PROTOCOL:
        raise ValueError("Changed 5.4.3 controls or protocol")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def checked(data, original):
    ref, p = vocoder.unpack(original), vocoder.unpack(data)
    changed = ref.hz != p.hz
    if (ref.length != p.length or not np.array_equal(ref.reflections, p.reflections)
            or not np.array_equal(ref.rms, p.rms)
            or np.any(changed & (~starts(ref.hz) | (p.hz != 0)))):
        raise ArithmeticError("Changed parameters outside authorized onset decisions")
    result = vocoder.decode(data)
    repeat = vocoder.decode(data)
    for field in ("excitation", "raw", "output"):
        y = getattr(result, field)
        if (y.shape != (p.length,) or not np.isfinite(y).all()
                or not np.array_equal(y, getattr(repeat, field))):
            raise ArithmeticError("Invalid or non-deterministic decoder output")
    return p, result.output


def first(mask):
    return int(np.argmax(mask)) if mask.any() else len(mask)


def onset_metrics(p, ref, nominal):
    voiced = p.hz > 0
    vowel = voiced[CUT:]
    original = ref.hz[CUT:] > 0
    removed = original & ~vowel
    goal = nominal*(1.05-.1*(p.centers[CUT:]-ONSET)/(p.length-ONSET))
    delay, initial = first(vowel), first(original)
    return dict(attack_blocks=CUT, affected=int(voiced[:CUT].any()),
                early=int(voiced[:CUT].sum()), removed_early=int((ref.hz[:CUT] > 0).sum()-voiced[:CUT].sum()),
                missed_first=int(not vowel[0]), missed_second=int(not vowel[1]),
                lost_first=int(removed[0]), lost_second=int(removed[1]),
                lost_later=int(removed[2:].sum()), delayed=int(delay > initial),
                delay_blocks=delay, added_blocks=delay-initial, absent=int(not vowel.any()),
                vowel_blocks=len(vowel), periodic=int(vowel.sum()),
                encoded_hits=int((abs(p.hz[CUT:]-goal) <= .05*goal).sum()),
                **{f"b{i+1}": int(value) for i, value in enumerate(voiced[:CUT])})


def evaluate(x, nominal=None):
    packets = encode_variants(x)
    frozen = baseline.evaluate(x, nominal)
    ref = vocoder.unpack(packets["5.4"])
    start = 0 if nominal is None else ONSET
    eligible = baseline.prior.eligible(x[start:].astype(float), nominal is None)
    reference_hits = None
    scores, attacks = {}, {}
    for method in METHODS:
        p, y = checked(packets[method], packets["5.4"])
        if reference_hits is None:
            t, hz = baseline.yin(y, start, eligible)
            goal = (baseline.yin(x, start, eligible)[1] if nominal is None
                    else nominal*(1.05-.1*t*FS/(len(x)-start)))
            reference_hits = abs(hz-goal) <= .05*goal
        elif packets[method] != packets["5.4"]:
            _, hz = baseline.yin(y, start, eligible)
        else:
            hz = reference_hz
        if method == "5.4":
            reference_hz = hz
        hits = abs(hz-goal) <= .05*goal
        over = int(max(abs(y)) > 1)
        scores[method] = dict(blocks=len(p.hz), proposals=int(starts(ref.hz).sum()),
                              vetoes=int((ref.hz != p.hz).sum()),
                              modified=int(packets[method] != packets["5.4"]),
                              windows=len(goal), targets=int(np.isfinite(goal).sum()),
                              hits=int(hits.sum()), gained=int((hits & ~reference_hits).sum()),
                              lost=int((~hits & reference_hits).sum()), over=over,
                              new_over=int(over and not frozen["output_over"]),
                              fixed_over=int(not over and frozen["output_over"]),
                              error=baseline.level_error(p.rms, y))
        if nominal is not None:
            attacks[method] = onset_metrics(p, ref, nominal)
    base = scores["5.4"]
    if (base["hits"] != frozen["hits"] or base["over"] != frozen["output_over"]
            or base["targets"] != frozen["targets"] or abs(base["error"]-frozen["output_error"]) > 1e-10):
        raise ArithmeticError("Frozen output mismatch")
    return frozen, scores, attacks


def summarize(label, cases, index, onset=None):
    for method in METHODS:
        rows = [r[index][method] for r in cases]
        result = dict(panel=label, method=method, clips=len(rows))
        if onset:
            result["onset"] = onset
        for key in rows[0]:
            values = [row[key] for row in rows]
            if key == "error":
                result["median_error_db"] = float(np.median(values))
            else:
                result[key] = sum(values)
        yield result


def check_attacks(rows):
    with (ROOT/"docs/vocoder_attacks_541.csv").open() as f:
        controls = {(r["panel"], r["onset"], r["block"]): r for r in csv.DictReader(f)}
    for r in rows:
        if r["method"] != "5.4":
            continue
        ref = controls[r["panel"], r["onset"], "all"]
        for key, field in (("clips", "clips"), ("attack_blocks", "blocks"), ("affected", "affected"),
                           ("early", "activations"), ("missed_first", "missed_first"),
                           ("missed_second", "missed_second")):
            if r[key] != int(ref[field]):
                raise ArithmeticError("5.4.1 onset counts changed")
        for i in range(1, CUT+1):
            if r[f"b{i}"] != int(controls[r["panel"], r["onset"], str(i)]["activations"]):
                raise ArithmeticError("5.4.1 block counts changed")


def decisions(attacks, scores):
    controls = {r["panel"]: r for r in scores if r["method"] == "5.4"}
    for method in METHODS[1:]:
        groups = [r for r in attacks if r["panel"] in PANELS and r["method"] == method
                  and r["onset"] != "all"]
        panels = [r for r in scores if r["method"] == method and r["panel"] != "synthetic"]
        if len(groups) != 6 or len(panels) != len(controls)-1:
            raise ValueError("Incomplete comparison")
        fewer = all(r["removed_early"] > 0 for r in groups)
        on_time = not any(r["lost_first"] or r["lost_second"] or r["delayed"] for r in groups)
        pitch = all(r["hits"] >= controls[r["panel"]]["hits"] for r in panels)
        peaks = not any(r["new_over"] for r in panels)
        level = all(r["median_error_db"] <= controls[r["panel"]]["median_error_db"]+.1 for r in panels)
        yield dict(method=method, fewer=int(fewer), on_time=int(on_time), pitch=int(pitch),
                   peaks=int(peaks), level=int(level), passed=int(fewer and on_time and pitch and peaks and level))


def tables(panels, include_dev):
    historical, scores, attacks = [], [], []
    for label, cases in panels.items():
        by_vowel = defaultdict(list)
        for vowel, _, result in cases:
            by_vowel[vowel].append(result[0])
        historical.extend(baseline.summarize(label, by_vowel, 20 if label == "dev" else 48))
    audit_vocoder.reconcile(historical, include_dev)
    synthetic = sum((panels[key] for key in PANELS), [])
    for label, cases in (*panels.items(), ("synthetic", synthetic)):
        scores.extend(summarize(label, [r for _, _, r in cases], 1))
        if label != "dev":
            for kind in ("all", "frication", "burst"):
                sub = [r for _, k, r in cases if kind == "all" or k == kind]
                attacks.extend(summarize(label, sub, 2, kind))
    check_attacks(attacks)
    return {"attacks": attacks, "scores": scores, "decision": list(decisions(attacks, scores))}


def run(output, include_dev=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    panels = {key: [] for key in PANELS}
    for (c, snr, x), expected in zip(stimuli(), product(conditions(), SNR), strict=True):
        if (c, snr) != expected:
            raise ValueError("Changed synthetic panel")
        label = "clean" if snr is None else f"{snr}dB"
        panels[label].append((c.vowel, c.onset, evaluate(x, c.pitch)))
    print("720 synthetic cases compared", flush=True)
    if include_dev:
        panels["dev"] = [(v, None, evaluate(x)) for v, x in recordings()]
        print("100 development cases compared", flush=True)
    results = tables(panels, include_dev)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in results.items():
        write_csv(output/f"vocoder_{name}_543.csv", rows)
    print("Historical controls verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-dev", action="store_true", help="Requires sealed 4.6.2 panel")
    run(**vars(parser.parse_args()))
