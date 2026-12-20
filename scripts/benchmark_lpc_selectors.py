"""Paired LPC order experiment. Synthetic signals only; CSV to stdout."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_pole_geometry import replication
from scripts.benchmark_pitch import mix
from signal_lab.lpc_selection import METHODS, CONTROLS, compare
from signal_lab.pole_models import ORDERS
from signal_lab.sources import _noise, generate
from signal_lab.vocal_tract import FS, synthesize

TARGETS = ((735,1430,2670), (307,2210,3140), (488,975,2470),
           (478,1870,2720), (352,838,2310), (592,1630,2880))


def fresh():
    for moving in (False, True):
        for i, start in enumerate(TARGETS):
            end = TARGETS[i-1] if moving else start
            for k, pitch in enumerate((103,151,213)):
                audio, ref = synthesize(start,end,widths=(81,110,157),seconds=.5,f0=pitch)
                for level in (None,30,20,10):
                    for j in range(1 if level is None else 4):
                        seed = 52000001+100000*int(moving)+10000*i+100*k+j*19
                        yield ("glide" if moving else "static",str(i),pitch,str(level or "clean"),
                               mix(audio.samples,seed,level),ref)


def controls():
    for name in ("Silence","Sine"):
        yield "control",name,0,"none",generate(name,seconds=.5,frequency=177).samples,None
    for seed in (3359,4793,6073,7731):
        x = _noise(4000,63000000+seed)
        for w in (0.,.88,-.88):
            y = x.copy()
            y[1:] += w*x[:-1]
            yield "control","noise",0,"none",y/max(abs(y)),None


def counts(fit, base, truth):
    y = fit.states[:,:3]
    seen = np.isfinite(y).all(1)
    p = fit.orders
    adj = (p[:-1]>0) & (p[1:]>0)
    c = Counter(frames=len(y),clips=1,detected=int(seen.sum()),pairs=int(adj.sum()),
                switches=int((adj & (p[:-1]!=p[1:])).sum()))
    for order in ORDERS:
        c[f"p{order}"] = int((p==order).sum())
    if truth is None:
        return c
    err = abs(y-truth)
    other = abs(base.states[:,:3]-truth)
    common = seen & np.isfinite(other).all(1)
    c["common"] = int(common.sum())
    c["error"] = err[common,2].sum()
    c["base_error"] = other[common,2].sum()
    for key,a,b in (("joint",(err<=100).all(1),(other<=100).all(1)),
                    ("f3",err[:,2]<=100,other[:,2]<=100)):
        c[key] = int(a.sum())
        c[key+"_gain"] = int((a & ~b).sum())
        c[key+"_loss"] = int((b & ~a).sum())
        c[key+"_win_clips"] = int(a.sum()>b.sum())
        c[key+"_loss_clips"] = int(a.sum()<b.sum())
    return c


def summarize(dataset):
    totals = defaultdict(Counter)
    for group,_,_,level,x,ref in dataset:
        results = compare(x,FS,methods=METHODS+CONTROLS)
        base = results["MDL"]
        # No reference is accessed until all tracks for this sample are complete.
        truth = ref.frequencies(base.times) if ref is not None else None
        for name,fit in results.items():
            totals[group,level,name].update(counts(fit,base,truth))
    for (group,level,name),c in totals.items():
        row = dict(group=group,snr=level,method=str(name))
        for field in ("clips","frames","detected","pairs","switches","p6","p8","p10","p12"):
            row[field] = c[field]
        for key in ("joint","f3"):
            for suffix in ("","_gain","_loss","_win_clips","_loss_clips"):
                row[key+suffix] = c.get(key+suffix,"")
            row[key+"_pct"] = round(100*c[key]/c["frames"],3) if key in c else ""
        row["common"] = c.get("common","")
        for field in ("error","base_error"):
            row[field+"_hz"] = round(c[field]/c["common"],3) if c["common"] else ""
        yield row


def check_dev(rows):
    with (ROOT/"docs/lpc_geometry_replication.csv").open() as stream:
        old = {(r["group"],r["snr"]):r for r in csv.DictReader(stream) if r["subset"]=="all"}
    for row in rows:
        if row["method"] not in ("8","10","MDL"):
            continue
        original = old[row["group"],row["snr"]]
        prefix = "mdl" if row["method"]=="MDL" else "p"+row["method"]
        if (row["f3"] != int(original[prefix+"_hit"]) or
                row["detected"] != int(original["frames"])-int(original[prefix+"_miss"])):
            raise ValueError("Frozen reference mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",choices=("dev","fresh"))
    args = parser.parse_args()
    if args.panel=="dev":
        rows = list(summarize(replication()))
        check_dev(rows)
    else:
        rows = list(summarize(fresh()))
    rows.extend(summarize(controls()))
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__=="__main__":
    main()
