"""4.8.4: synthetic F2 history audit; no reference enters inference."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_formant_cuts as cuts
from signal_lab.formant_history import components, diagnose, exposure
from signal_lab.formant_tradeoffs import reconstruct, state
from signal_lab.smoothing_context import variance, widths

prior = cuts.prior
MANIFEST = "84b817303b088bba3af34019b2cfd99f3f2756d3ae7da9869760d2657278e2bb"
EVENTS = ("gain", "loss", "kept", "miss")


def verify():
    cuts.verify()
    manifest = ROOT/"docs/formant_cuts_483.sha256"
    if prior.digest(manifest) != MANIFEST:
        raise ValueError("Changed 4.8.3 manifest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        if prior.digest(ROOT/name) != expected:
            raise ValueError(f"Changed frozen file: {name}")


def verify_table(name, rows):
    with (ROOT/f"docs/formant_cuts_{name}_483.csv").open(newline="") as stream:
        for old, new in zip(csv.DictReader(stream), rows, strict=True):
            if old != {k: str(v) for k, v in new.items()}:
                raise ArithmeticError(f"4.8.3 parity failure: {name}")


def infer(audio):
    times, series = prior.infer(audio)
    base, variant, pools = reconstruct(audio, times, series)
    traces = {}
    for name, trace in zip(cuts.PATHS, (base, variant), strict=True):
        bw = widths(trace, pools)
        result = diagnose(trace.measured, bw)
        if not np.array_equal(result[0]["shared"].final, series[name], equal_nan=True):
            raise ArithmeticError("Shared trajectory mismatch")
        traces[name] = (trace.measured, bw, *result)
    return times, traces


def outcome(a, b, ref):
    return state(abs(a-ref) <= 100, abs(b-ref) <= 100)


def joint(a, b, ref):
    return state((abs(a-ref) <= 100).all(), (abs(b-ref) <= 100).all())


def band(z):
    return "low" if z <= 1 else "mid" if z <= 2 else "high"


def passes(p, i, final):
    return dict(start=p.start[i], stop=p.stop[i], prediction=p.prediction[i],
                innovation=p.innovation[i], s=p.s[i], gain=p.gain[i], filtered=p.filtered[i],
                backward=p.raw[i, 1]-p.filtered[i], guard=final-p.raw[i, 1], final=final)


def frame(label, hz, bw, paths, base, keep, ref, i):
    a, b = paths["shared"].final[i], paths["spare_f2"].final[i]
    row = dict(**label, frame=i, context=exposure(base, keep, i), ref=ref[1],
               dp=hz[i, 1], bw=bw[i, 1], r=variance(bw[i, 1]),
               filtered=outcome(base.filtered[i], keep.filtered[i], ref[1]),
               f2=outcome(a[1], b[1], ref[1]), joint=joint(a, b, ref),
               **components(base, keep, paths, i))
    for prefix, p, value in (("shared", base, a[1]), ("keep", keep, b[1])):
        for key, v in passes(p, i, value).items():
            row[prefix+"_"+key] = v if np.isfinite(v) else ""
    return row


def edge_rows(label, hz, bw, shared, joins, mask, ref):
    for join in joins:
        j, a, b = join.edge, join.start, join.stop
        z = abs(join.innovation)/np.sqrt(join.s)
        for side, start, stop in (("before", a, j), ("after", j, b)):
            indices = np.flatnonzero(mask[start:stop])+start
            if not len(indices):
                continue
            old = shared.final[indices]
            new = join.final[indices-a]
            target = ref[indices]
            f2 = Counter(outcome(x, y, t) for x, y, t in
                         zip(old[:, 1], new[:, 1], target[:, 1], strict=True))
            events = Counter(joint(x, y, t) for x, y, t in zip(old, new, target, strict=True))
            at_edge = side == "after" and mask[j]
            yield dict(**label, edge=j, start=a, stop=b, side=side, frames=len(indices),
                       jump_f3=hz[j, 2]-hz[j-1, 2], dp=hz[j, 1], r=variance(bw[j, 1]),
                       prediction=join.prediction, innovation=join.innovation, s=join.s,
                       z=z, band=band(z), gain=join.gain, filtered=join.filtered,
                       edge_ref=ref[j, 1] if at_edge else "",
                       edge_filtered=outcome(hz[j, 1], join.filtered, ref[j, 1]) if at_edge else "",
                       edge_f2=outcome(old[0, 1], new[0, 1], target[0, 1]) if at_edge else "",
                       edge_shared=old[0, 1] if at_edge else "", edge_joined=new[0, 1] if at_edge else "",
                       **{"f2_"+k: f2[k] for k in EVENTS}, **{"joint_"+k: events[k] for k in EVENTS},
                       error_change=float((abs(new[:, 1]-target[:, 1])-abs(old[:, 1]-target[:, 1])).sum()),
                       fallback=int(join.fallback[indices-a].sum()))


def collect(summary, frames, edges, label, trace, mask, ref):
    hz, bw, paths, base, keep, joins = trace
    shared = paths["shared"]
    edges.extend(edge_rows(label, hz, bw, shared, joins, mask, ref))
    for i in np.flatnonzero(mask):
        stats = Counter(frames=1)
        context = "missing"
        if np.isfinite(shared.final[i]).all():
            row = frame(label, hz, bw, paths, base, keep, ref[i], i)
            context = row["context"]
            if context != "none":
                frames.append(row)
            elif row["f2"] in ("gain", "loss") or row["joint"] in ("gain", "loss"):
                raise ArithmeticError("Changed event without extra context")
            stats["detected"] = 1
            for k in ("filtered", "f2", "joint"):
                stats[k+"_"+row[k]] = 1
            for k in ("dp", "shared_final", "keep_final"):
                stats[k] = abs(row[k]-row["ref"])
            for k in ("forward_delta", "backward_delta", "guard_delta"):
                stats[k] = abs(row[k])
        for v, s, r, c in product(("all", label["vowel"]), ("all", label["snr"]),
                                   ("voiced", label["region"]), ("all", context)):
            summary[label["path"], v, s, r, c].update(stats)


def summarize(groups):
    rows = []
    for (path, vowel, level, region, context), counts in sorted(groups.items()):
        n = counts["detected"]
        row = dict(path=path, vowel=vowel, snr=level, region=region, context=context,
                   frames=counts["frames"], detected=n)
        for stage in ("filtered", "f2", "joint"):
            values = {stage+"_"+e: counts[stage+"_"+e] for e in EVENTS}
            if sum(values.values()) != n:
                raise ArithmeticError("Incomplete event counts")
            row.update(values)
        for key in ("dp", "shared_final", "keep_final", "forward_delta", "backward_delta", "guard_delta"):
            row["mean_abs_"+key] = round(counts[key]/n, 6) if n else ""
        rows.append(row)
    for path in cuts.PATHS:
        totals = groups[path, "all", "all", "voiced", "all"]
        focus = groups[path, "i", "10", "transition", "all"]
        if (totals["frames"], totals["detected"], focus["frames"]) != (14400, 14292, 288):
            raise ArithmeticError("Incomplete synthetic panel")
    return rows


def run(output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    cohort = defaultdict(list)
    with (ROOT/"docs/formant_context_frames_482.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            cohort[int(row["config"]), row["snr"]].append(
                {k: row[k] for k in ("config", "frame", "snr", "vowel", "region", "event", "role")})
    results = defaultdict(prior.Totals), defaultdict(Counter), Counter()
    groups, frames, edges, events = defaultdict(Counter), [], [], []
    expected = product(prior.conditions(), prior.SNR)
    for i, ((condition, level, audio), key) in enumerate(zip(prior.stimuli(), expected, strict=True)):
        if key != (condition, level):
            raise ArithmeticError("Unexpected stimulus order")
        times, traces = infer(audio)
        paths = {name: trace[2] for name, trace in traces.items()}
        ref, regions = condition.reference(times), prior.masks(times)
        snr, config = str(level or "clean"), i//len(prior.SNR)+1
        cuts.collect(*results, condition, snr, regions, ref, paths)
        rows = cohort.get((config, snr), [])
        cuts.revisit(rows, paths, ref)
        events.extend(rows)
        for name, trace in traces.items():
            for region in ("transition", "steady"):
                label = dict(path=name, config=config, vowel=condition.vowel, snr=snr, region=region)
                collect(groups, frames, edges, label, trace, regions[region], ref)
        if (i+1) % 120 == 0:
            print(f"Processed {i+1} stimuli", flush=True)
    joint_rows, roles = cuts.tables(*results[:2])
    for name, rows in (("joint", joint_rows), ("roles", roles),
                       ("decision", cuts.decisions(*results)), ("events", events)):
        verify_table(name, rows)
    summary = summarize(groups)
    verify()
    output.mkdir(mode=0o700)
    for name, rows in (("summary", summary), ("frames", frames), ("edges", edges)):
        prior.write_csv(output/f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
