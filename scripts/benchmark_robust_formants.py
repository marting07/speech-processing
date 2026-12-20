"""Paired stage 4.1 ablations. No input files, fitted models or participant data."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_formants import cases
from scripts.benchmark_pitch import mix
from signal_lab.formants import analyze_formants, smooth
from signal_lab.pole_models import MODELS, RULES, ORDERS, prepare, fit_bank
from signal_lab.robust_formants import observations, adaptive_filter
from signal_lab.vocal_tract import synthesize, FS
from signal_lab.sources import _noise


def fresh():
    targets = ((686,1490,2715),(410,2020,2840),(362,957,2406),(537,1225,2615))
    for j,start in enumerate(targets):
        for moving in (False,True):
            end = targets[(j+1)%len(targets)] if moving else start
            for f0 in (112,169,223):
                audio,ref = synthesize(start,end,widths=(79,112,158),seconds=.46,f0=f0)
                for level in (None,30,20,10):
                    for seed in ((0,) if level is None else (4007,8089)):
                        key = 2000000+seed+100000*j+1000*moving+f0
                        y = mix(audio.samples,key,level)
                        yield ("glide" if moving else "static",str(j),f0,
                               str(level) if level else "clean",y,ref)
    for seed in (3437,4009,6353):
        x = _noise(3680,3000000+seed)
        for kind,weight in (("white",0.),("low",.88),("high",-.88)):
            y = x.copy()
            y[1:] += weight*x[:-1]
            yield "control",kind,0,"none",y/max(abs(y)),None


def variants(panel, models):
    for model in models:
        bank = fit_bank(panel,model)
        for rule in RULES:
            orders,roots = bank.select(rule)
            f,b = observations(panel,roots,False)
            yield model,rule,"width","fixed",orders,smooth(f,panel.dt)[:,:3],b
            if rule not in ("AIC","MDL",8):
                continue
            f,b = observations(panel,roots,False,bands_only=True)
            yield model,rule,"bands","fixed",orders,smooth(f,panel.dt)[:,:3],b
            f,b = observations(panel,roots,True)
            yield model,rule,"temporal","fixed",orders,smooth(f,panel.dt)[:,:3],b
            states,_ = adaptive_filter(f,b,panel.dt)
            yield model,rule,"temporal","adaptive",orders,states[:,:3],b


def summarize(dataset):
    totals = {}
    for group,name,f0,level,x,ref in dataset:
        panel = prepare(x,FS)
        baseline = analyze_formants(x,FS,order=8).states[:,:3]
        truth = ref.frequencies(panel.times) if ref else None
        before = np.all(abs(baseline-truth)<=100,axis=1) if ref else None
        for model,rule,selection,filtering,orders,y,b in variants(panel,MODELS):
            if (model,rule,selection)==("Levinson",8,"width"):
                np.testing.assert_allclose(y,baseline,atol=1e-5,rtol=0)
            key = group,level,model,rule,selection,filtering
            r = totals.setdefault(key,np.zeros(18))
            ok = np.isfinite(y).all(1)
            r[0] += len(y)
            r[1] += ok.sum()
            r[14:] += [(orders==p).sum() for p in ORDERS]
            if ref is None:
                continue
            good = np.all(abs(y-truth)<=100,axis=1)
            r[2] += good.sum()
            r[3] += (good & ~before).sum()
            r[4] += (~good & before).sum()
            r[5:8] += abs(y[ok]-truth[ok]).sum(0)
            r[8:11] += abs(b[ok]-ref.bandwidths).sum(0)
            adj = ok[1:] & ok[:-1]
            r[11] += adj.sum()
            r[12] += abs(np.diff(y-truth,axis=0)[adj]).sum()
            r[13] += before.sum()
    for (group,level,model,rule,selection,filtering),r in totals.items():
        ref = group!="control"
        errors = [round(v/r[1],3) if ref and r[1] else "" for v in r[5:11]]
        yield dict(group=group,snr=level,model=model,order=rule,selection=selection,
                   kalman=filtering,frames=int(r[0]),detected=int(r[1]),
                   correct=int(r[2]) if ref else "",accuracy=round(100*r[2]/r[0],3) if ref else "",
                   gains=int(r[3]) if ref else "",losses=int(r[4]) if ref else "",
                   f1=errors[0],f2=errors[1],f3=errors[2],bw1=errors[3],bw2=errors[4],bw3=errors[5],
                   pairs=int(r[11]),change=round(r[12]/(3*r[11]),3) if r[11] else "",
                   baseline_correct=int(r[13]) if ref else "",
                   **{f"p{p}":int(v) for p,v in zip(ORDERS,r[14:])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",choices=["dev","fresh"])
    args = parser.parse_args()
    dataset = fresh() if args.panel=="fresh" else (c for c in cases() if c[0]!="extra")
    rows = list(summarize(dataset))
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__=="__main__":
    main()
