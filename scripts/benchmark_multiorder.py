"""Stage 4.2 synthetic comparison. All methods see identical audio, not targets."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import chain
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_pole_geometry import replication
from scripts.benchmark_lpc_selectors import controls
from scripts.benchmark_pitch import mix
from signal_lab.multiorder import compare
from signal_lab.pole_models import ORDERS
from signal_lab.vocal_tract import FS, synthesize


def fresh():
    points = ((715,1390,2620),(312,2180,3075),(476,943,2425),
              (454,1880,2790),(363,882,2320),(568,1600,2910))
    for moving in (False,True):
        for i,start in enumerate(points):
            end = points[i-1] if moving else start
            for k,pitch in enumerate((113,159,217)):
                audio,ref = synthesize(start,end,widths=(76,114,154),seconds=.5,f0=pitch)
                for level in (None,30,20,10):
                    for j in range(1 if level is None else 4):
                        seed = 85000003 + int(moving)*100000 + i*10000 + k*100 + j*17
                        yield ("glide" if moving else "static",str(i),pitch,str(level or "clean"),
                               mix(audio.samples,seed,level),ref)


def metrics(fit, base, truth):
    y, p = fit.states[:,:3], fit.orders
    valid = np.isfinite(y).all(1)
    adjacent = valid[1:] & valid[:-1]
    mixed = valid & (p != p[:,:1]).any(1)
    counts = Counter(clips=1, frames=len(y), detected=int(valid.sum()), mixed=int(mixed.sum()),
                     pairs=int(adjacent.sum()), switches=int((adjacent & (np.diff(p,axis=0)!=0).any(1)).sum()))
    for i in range(3):
        for order in ORDERS:
            counts[f"f{i+1}_p{order}"] = int((p[:,i]==order).sum())
    if truth is None:
        return counts
    err = abs(y-truth)
    other = abs(base.states[:,:3]-truth)
    hit, ref = err<=100, other<=100
    joint, before = hit.all(1), ref.all(1)
    common = valid & np.isfinite(other).all(1)
    counts["common"] = int(common.sum())
    counts["mixed_joint"] = int((joint & mixed).sum())
    counts["common_joint"] = int((joint & common).sum())
    counts["common_base_joint"] = int((before & common).sum())
    counts["raw_joint"] = int((abs(fit.measured-truth)<=100).all(1).sum())
    for i in range(3):
        counts[f"f{i+1}_error"] = err[common,i].sum()
        counts[f"f{i+1}_base_error"] = other[common,i].sum()
    for field, a, b in (("joint",joint,before),("f1",hit[:,0],ref[:,0]),
                        ("f2",hit[:,1],ref[:,1]),("f3",hit[:,2],ref[:,2])):
        counts[field] = int(a.sum())
        counts[field+"_gain"] = int((a & ~b).sum())
        counts[field+"_loss"] = int((~a & b).sum())
        counts[field+"_win_clips"] = int(a.sum()>b.sum())
        counts[field+"_loss_clips"] = int(a.sum()<b.sum())
    return counts


def summarize(dataset):
    totals = defaultdict(Counter)
    for group,_,_,level,x,ref in dataset:
        fits = compare(x,FS)
        base = fits["Hybrid"]
        truth = ref.frequencies(base.times) if ref is not None else None
        for name,fit in fits.items():
            totals[group,level,name].update(metrics(fit,base,truth))
    fields = list(dict.fromkeys(key for c in totals.values() for key in c))
    for (group,level,name),counts in totals.items():
        row = dict(group=group,snr=level,method=str(name))
        for key in fields:
            if key.endswith("_error"):
                row[key+"_hz"] = round(counts[key]/counts["common"],3) if counts["common"] else ""
            else:
                row[key] = counts.get(key,"")
        for key in ("joint","f1","f2","f3"):
            row[key+"_pct"] = round(100*counts[key]/counts["frames"],3) if key in counts else ""
        yield row


def check_dev(rows):
    with (ROOT/"docs/lpc_selectors_dev.csv").open() as stream:
        old = {(r["group"],r["snr"],r["method"]):r for r in csv.DictReader(stream)
               if r["method"] in ("Hybrid","Feasible MDL","8")}
    for row in rows:
        if row["method"] in ("Hybrid","Feasible MDL","8"):
            prior = old.pop((row["group"],row["snr"],row["method"]))
            for k in ("frames","detected","joint","f3"):
                if str(row[k]) != prior[k]:
                    raise ValueError(f"Frozen control mismatch: {k}")
    if old:
        raise ValueError("Missing controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",choices=("dev","fresh"))
    args = parser.parse_args()
    data = replication() if args.panel=="dev" else fresh()
    rows = list(summarize(chain(data,controls())))
    if args.panel=="dev":
        check_dev(rows)
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
