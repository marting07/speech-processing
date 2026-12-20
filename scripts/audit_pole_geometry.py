"""Post hoc F3 pole geometry and paired MDL scores. No model changes or file writes."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_lpc_order import challenge, TOL
from scripts.benchmark_pitch import mix
from signal_lab.pole_models import ORDERS, burg, fit_bank, information_scores, prepare
from signal_lab.robust_formants import evaluate
from signal_lab.vocal_tract import FS, synthesize

POINTS = ((724, 1380, 2630), (342, 2140, 3060), (496, 964, 2490),
          (452, 1790, 2825), (374, 908, 2330), (568, 1590, 2920))


def replication():
    for moving in (False, True):
        for i, start in enumerate(POINTS):
            end = POINTS[(i+1) % len(POINTS)] if moving else start
            for j, pitch in enumerate((109, 163, 219)):
                audio, ref = synthesize(start, end, widths=(77, 115, 148), seconds=.5, f0=pitch)
                for level in (None, 30, 20, 10):
                    for repeat in range(1 if level is None else 4):
                        seed = 9200003 + 100000*int(moving) + 10000*i + 100*j + 11*repeat
                        yield ("glide" if moving else "static", str(i), pitch, str(level or "clean"),
                               mix(audio.samples, seed, level), ref)


def scores(panel, bank):
    frames = panel.frames[panel.periodic]
    criteria = information_scores(frames, dict(burg(frames)))["MDL"]
    selected = np.array(ORDERS)[criteria.argmin(axis=1)]
    if not np.array_equal(selected, bank.orders["MDL"][panel.periodic]):
        raise ValueError("MDL replay mismatch")
    delta = np.full(len(panel.times), np.nan)
    delta[panel.periodic] = criteria[:, ORDERS.index(10)] - criteria[:, ORDERS.index(8)]
    n = frames.shape[1] - max(ORDERS)
    reduction = -100*np.expm1((delta-2*np.log(n))/n)
    return delta, reduction


def geometry(roots, target, spectrum):
    """Measure offsets relative to true F3, not purported root identities across orders."""
    valid = (roots.imag > 1e-7) & (np.abs(roots) < 1)
    radius = np.where(valid, abs(roots), np.nan)
    freq = np.where(valid, FS*np.angle(roots)/(2*np.pi), np.nan)
    width = -FS*np.log(radius)/np.pi
    offset = freq - target[:, None]
    distance = np.where(valid, abs(offset), np.inf)
    index = np.arange(len(target)), distance.argmin(axis=1)
    nearest = distance[index]
    below = np.where(offset < 0, distance, np.inf).min(axis=1)
    above = np.where(offset > 0, distance, np.inf).min(axis=1)
    # Only F3 candidates in the reference band can pass the downstream test.
    near = distance <= TOL
    admissible = near & (freq >= 100) & (freq <= 3750) & (width >= 10) & (width <= 600)
    grid = np.arange(spectrum.shape[1])*FS/(2*(spectrum.shape[1]-1))
    floor = spectrum.max(axis=1)*10**(-45/20)
    supported = np.zeros(len(target), bool)
    for i, j in zip(*np.nonzero(admissible)):
        supported[i] |= spectrum[i, abs(grid-freq[i,j]) <= 180].max() >= floor[i]
    return dict(near=nearest <= TOL, supported=supported, narrow=nearest <= 50,
                wide=nearest <= 150, bracket=(below <= 500) & (above <= 500),
                below=below, above=above, offset=offset[index], distance=nearest,
                radius=radius[index], bandwidth=width[index], count=valid.sum(axis=1))


def temporal(orders, near):
    """At risk only immediately after a periodic frame with a pole in the chosen band."""
    prior = np.r_[0, orders[:-1]]
    risk = (orders == 10) & np.r_[False, near[:-1]]
    return {"from8": risk & (prior == 8), "stay10": risk & (prior == 10),
            "other": risk & (prior != 8) & (prior != 10)}


def analyze_clip(x, ref):
    panel = prepare(x, FS)
    bank = fit_bank(panel, "Burg")
    fits = {p: evaluate(panel, bank, p) for p in (8, 10, "MDL")}
    delta, reduction = scores(panel, bank)
    # Truth becomes available only after fitting, association and filtering.
    target = ref.frequencies(panel.times)[:, 2]
    data = dict(order=fits["MDL"].orders, delta=delta, reduction=reduction)
    for p, fit in fits.items():
        prefix = "mdl" if p == "MDL" else f"p{p}"
        data[prefix+"_hit"] = abs(fit.states[:, 2]-target) <= TOL
        data[prefix+"_raw"] = abs(fit.measured[:, 2]-target) <= TOL
        data[prefix+"_miss"] = ~np.isfinite(fit.measured[:, 2])
        if p == "MDL":
            continue
        z = bank.roots.get(p, np.full((len(target), p), np.nan+1j*np.nan))
        if not np.isfinite(z[panel.periodic]).all():
            raise ValueError("Unresolved polynomial; do not classify as a lost pole")
        for field, values in geometry(z, target, panel.magnitude).items():
            data[prefix+"_"+field] = values
    selected_near = np.zeros(len(target), bool)
    for p in ORDERS:
        chosen = data["order"] == p
        if not chosen.any():
            continue
        if p in (8,10):
            selected_near[chosen] = data[f"p{p}_near"][chosen]
        else:
            roots = bank.roots[p][chosen]
            if not np.isfinite(roots).all():
                raise ValueError("Unresolved selected polynomial")
            stable = (roots.imag > 1e-7) & (abs(roots) < 1)
            near = abs(FS*np.angle(roots)/(2*np.pi)-target[chosen,None]) <= TOL
            selected_near[chosen] = np.any(stable & near, axis=1)
    data["mdl_near"] = selected_near
    data.update(temporal(data["order"], selected_near))
    return data


def subsets(d):
    eligible = d["order"] > 0
    ten = d["order"] == 10
    lost = d["p8_near"] & ~d["p10_near"]
    gained = ~d["p8_near"] & d["p10_near"]
    yield "all", np.ones(len(ten), bool)
    yield "eligible", eligible
    yield "pair_prefers10", d["delta"] < 0
    yield "lost", lost
    yield "gained", gained
    yield "chosen10", ten
    yield "chosen10_lost", ten & lost
    yield "chosen10_gained", ten & gained
    yield "chosen10_both", ten & d["p8_near"] & d["p10_near"]
    yield "chosen10_neither", ten & ~d["p8_near"] & ~d["p10_near"]
    yield "chosen10_8hit_mdlmiss", ten & d["p8_hit"] & ~d["mdl_hit"]
    yield "chosen10_lost_bracket", ten & lost & d["p10_bracket"]
    for key in ("from8", "stay10", "other"):
        yield "risk_"+key, d[key]
        yield "drop_"+key, d[key] & ~d["p10_near"]
    margin = -d["delta"]
    yield "chosen10_margin_le2", ten & (margin <= 2)
    yield "chosen10_margin_2to10", ten & (margin > 2) & (margin <= 10)
    yield "chosen10_margin_gt10", ten & (margin > 10)
    for i in np.unique(d["point"]):
        yield f"chosen10_target_{i}", ten & (d["point"] == i)


def quantile(values, q=.5):
    a = values[np.isfinite(values)]
    return round(float(np.quantile(a, q)), 4) if len(a) else ""


def describe(d, mask):
    x = {k: v[mask] for k, v in d.items()}
    lost = x["p8_near"] & ~x["p10_near"]
    gained = ~x["p8_near"] & x["p10_near"]
    row = dict(frames=len(lost), clips=len(np.unique(x["clip"])),
               eligible=int((x["order"] > 0).sum()), chosen10=int((x["order"] == 10).sum()),
               prefers10=int((x["delta"] < 0).sum()), lost=int(lost.sum()), gained=int(gained.sum()),
               lost50=int((x["p8_narrow"] & ~x["p10_narrow"]).sum()),
               lost150=int((x["p8_wide"] & ~x["p10_wide"]).sum()),
               lost_bracket=int((lost & x["p10_bracket"]).sum()),
               lost_extra_pair=int((lost & (x["p10_count"] > x["p8_count"])).sum()),
               lost_lower=int((lost & (x["p10_offset"] < 0)).sum()),
               lost_higher=int((lost & (x["p10_offset"] > 0)).sum()),
               delta_q25=quantile(x["delta"], .25), delta=quantile(x["delta"]),
               delta_q75=quantile(x["delta"], .75), reduction_pct=quantile(x["reduction"]))
    for p in ("p8","p10","mdl"):
        for name in ("near","hit","raw","miss"):
            row[p+"_"+name] = int(x[p+"_"+name].sum())
        if p == "mdl":
            continue
        row[p+"_supported"] = int(x[p+"_supported"].sum())
        row[p+"_with_pair"] = int((x[p+"_count"] > 0).sum())
        for name in ("offset","distance","radius","bandwidth","below","above"):
            row[p+"_"+name] = quantile(x[p+"_"+name])
    row["p8_only_hit"] = int((x["p8_hit"] & ~x["p10_hit"]).sum())
    row["p10_only_hit"] = int((~x["p8_hit"] & x["p10_hit"]).sum())
    return row


def summarize(dataset):
    groups = defaultdict(list)
    for clip, (group, point, _, level, samples, ref) in enumerate(dataset):
        data = analyze_clip(samples, ref)
        n = len(data["order"])
        data.update(point=np.full(n, int(point)), clip=np.full(n, clip))
        groups[group, level].append(data)
    for (group, level), clips in groups.items():
        d = {k: np.concatenate([c[k] for c in clips]) for k in clips[0]}
        for label, mask in subsets(d):
            yield dict(group=group, snr=level, subset=label, **describe(d, mask))


def check_replay(rows):
    labels = {"all":"all", "chosen10":"order_10", "chosen10_8hit_mdlmiss":"fixed_f3_only_10"}
    with (ROOT/"docs/lpc_order_challenge.csv").open() as stream:
        expected = {(r["group"], r["snr"], r["subset"]): r for r in csv.DictReader(stream)
                    if r["subset"] in labels.values()}
    for r in rows:
        if r["subset"] not in labels:
            continue
        old = expected.pop((r["group"], r["snr"], labels[r["subset"]]))
        fields = {"frames":"frames", "chosen10":"p10", "p8_hit":"fixed_f3",
                  "mdl_hit":"mdl_f3", "p8_near":"fixed_near", "mdl_near":"mdl_near",
                  "p8_supported":"fixed_supported"}
        if r["subset"] != "all":
            fields.update(lost="fixed_pole_only", gained="mdl_pole_only", p10_supported="mdl_supported")
        for a, b in fields.items():
            if r[a] != int(old[b]):
                raise ValueError(f"Replay mismatch: {a}")
    if expected:
        raise ValueError("Incomplete replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("replay", "replication"))
    args = parser.parse_args()
    rows = list(summarize(challenge() if args.panel == "replay" else replication()))
    if args.panel == "replay":
        check_replay(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
