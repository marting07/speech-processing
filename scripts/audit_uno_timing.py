"""Run 4.3.2 against a read-only 4.3.1 lock; write only to a fresh private folder."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.vowel_agreement import consensus, review
from scripts.vowel_plates import cohort, display_spectrum, fingerprint
from signal_lab.uno_timing import alignment, onset, replay, transitions


def inputs(folder):
    cases = list(cohort())
    a, b, current = review(folder/"a.csv", folder/"b.csv", fingerprint(cases),
                           {k for k, _, _ in cases})
    if current != json.loads((folder/"lock.json").read_text()):
        raise ValueError("Cohort, annotations or rules do not match 4.3.1")
    uno = [(k, x) for k, word, x in cases if word == "uno"]
    if len(uno) != 30 or len({k for k, _ in uno}) != 30:
        raise ValueError("Expected the 30 distinct development cases")
    uno.sort(key=lambda item: sha256(("uno-432:" + item[0]).encode()).digest())
    return uno, a, b


def sheet(path, code, x):
    """No marks, scores, or earlier identifiers on the reader's sheet."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(13, 7), dpi=110, layout="constrained")
    full, detail, spectrum = fig.subplots(3, height_ratios=(1, 1, 3))
    time = np.arange(len(x))/8
    full.set_title(f"{code}   /uno/    |    ms", loc="left")
    full.plot(time, x, color="#174663", lw=.65)
    full.set(xlim=(0, 1000), yticks=[])
    # Use the entire span above -50 dB peak, including quiet margins.
    active = time[abs(x) > abs(x).max()*10**(-2.5)]
    start, stop = (0, 1000) if not active.size else (
        max(0, 10*np.floor(active[0]/10)-40), min(1000, 10*np.ceil(active[-1]/10)+40))
    full.axvspan(start, stop, color="#2b8984", alpha=.1)
    detail.plot(time, x, color="#174663", lw=.8)
    detail.set_yticks([])
    spectrum.imshow(display_spectrum(x), origin="lower", cmap="inferno", vmin=-48, vmax=0,
                    extent=(-1, 999, -15.625, 4015.625), aspect="auto")
    spectrum.set(xlabel="ms", ylabel="Hz", ylim=(0, 4000))
    step = 10 if stop-start <= 300 else 20 if stop-start <= 600 else 50
    for axis in (detail, spectrum):
        axis.set_xticks(np.arange(step*np.ceil(start/step), stop+1, step))
        axis.set_xlim(start, stop)
        axis.grid(alpha=.25)
    fig.savefig(path)
    fig.clear()


def diagnose(x, a, b):
    search = replay(x)
    profile = transitions(x)
    ref = consensus(a, b)
    count = int(a is not None) + int(b is not None)
    status = "agreed" if ref else ("neither", "single", "discordant")[count]
    c, v = search.selected, profile.valley
    row = dict(status=status, center_ms=c, active_mid_ms=search.midpoint,
               eligible=int(search.eligible.sum()), unrestricted=search.unrestricted_count,
               max_voiced_run=search.max_voiced_run, **onset(x),
               valley_ms=v, max_depth_db=profile.depth,
               center_minus_valley_ms=None if c is None or v is None else c-v)
    for key, reading in (("consensus", ref), ("a", a), ("b", b)):
        if reading is not None:
            metric = alignment(search, reading.start, reading.end)
            row.update({f"{key}_{k}": value for k, value in metric.items()})
    return row


def summary(rows):
    agreed = [r for r in rows if r["status"] == "agreed"]
    selected = [r for r in rows if r["center_ms"] is not None]
    rises = [r for r in rows if r["rise_ms"] is not None and r["rise_ms"] <= 5]
    deltas = [r["center_minus_valley_ms"] for r in rows
              if r["center_minus_valley_ms"] is not None]
    result = dict(total=len(rows), status=dict(Counter(r["status"] for r in rows)),
                  windows=len(selected), first_5ms=sum(r["edge_active"] for r in rows),
                  quiet_lead=sum(r["quiet_lead"] for r in rows), fast_rise=len(rises),
                  quiet_then_fast=sum(r["quiet_lead"] for r in rises),
                  onsets=sum(r["onset_ms"] is not None for r in rows),
                  valleys=sum(r["valley_ms"] is not None for r in rows),
                  before_valley=sum(d < -20 for d in deltas),
                  near_valley=sum(abs(d) <= 20 for d in deltas),
                  after_valley=sum(d > 20 for d in deltas),
                  full_overlap=sum(r["consensus_overlap_ms"] == 70 for r in agreed),
                  partial_overlap=sum(0 < (r["consensus_overlap_ms"] or 0) < 70 for r in agreed),
                  late_misses=sum(r["consensus_loss_reason"] != "inside" and
                                  (r["consensus_offset_ms"] or 0) > 0 for r in agreed))
    for key in ("consensus", "a", "b"):
        field = key + "_loss_reason"
        result[key] = dict(Counter(r[field] for r in rows if field in r))
    misses = [r for r in agreed if r["consensus_loss_reason"] == "ranking"]
    result["ranked_later_energy_higher"] = sum(r["consensus_offset_ms"] > 0 and
                                               r["consensus_energy_advantage_db"] > 0 for r in misses)
    result["no_window"] = dict(Counter("midpoint" if r["unrestricted"] else "short_run"
                                       for r in rows if r["center_ms"] is None))
    for subset, group, fields in (
            ("all", rows, ("onset_ms", "rise_ms", "center_minus_valley_ms")),
            ("agreed", agreed, ("duration_ms", "offset_ms", "overlap_ms")),
            ("ranking", misses, ("relative_score", "energy_advantage_db",
                                 "periodicity_advantage_db", "offset_ms"))):
        for name in fields:
            key = name if subset == "all" else "consensus_" + name
            values = [r[key] for r in group if r[key] is not None]
            if values:
                result[f"{subset}_{name}_min_median_max"] = [
                    round(float(v), 4) for v in (min(values), median(values), max(values))]
    return result


def run(source, output, make_sheets):
    uno, a, b = inputs(source)
    output.mkdir(mode=0o700, exist_ok=False)
    blind = output/"blind"
    if make_sheets:
        blind.mkdir(mode=0o700)
    rows = []
    for i, (key, x) in enumerate(uno, 1):
        code = f"U{i:02}"
        if make_sheets:
            sheet(blind/(code+".png"), code, x)
        rows.append(dict(case=code, **diagnose(x, a[key], b[key])))
    if make_sheets:
        with (blind/"blank.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case", "onset_quality", "u_start_ms", "u_end_ms",
                             "n_start_ms", "n_end_ms", "o_start_ms", "o_end_ms", "notes"])
            writer.writerows([[r["case"]] + [""]*8 for r in rows])
    with (output/"timing.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(summary(rows), indent=2, sort_keys=True) + "\n"
    (output/"summary.json").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sheets", action="store_true")
    args = parser.parse_args()
    run(args.source, args.output, args.sheets)
