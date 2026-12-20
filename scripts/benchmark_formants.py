"""Reproducible stage 4 evaluation. Only locally synthesized data."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from signal_lab.formants import analyze_formants
from signal_lab.vocal_tract import VOWELS, FS, synthesize
from signal_lab.sources import generate, _noise
from scripts.benchmark_pitch import mix


def cases():
    for j,(name,start) in enumerate(VOWELS.items()):
        for f0 in (105,145,215):
            audio,ref = synthesize(start,f0=f0,seconds=.52)
            yield "static",name,f0,"clean",audio.samples,ref
            for snr in (30,20,10):
                for seed in (619,911,1289):
                    x = mix(audio.samples,seed+10000*j+100*f0,snr)
                    yield "static",name,f0,str(snr),x,ref
        for end in VOWELS:
            if name != end:
                audio,ref = synthesize(start,VOWELS[end],f0=133,seconds=.52)
                yield "glide",name+end,133,"clean",audio.samples,ref
    for kind in ("Silence","Sine","White noise"):
        yield "control",kind,0,"none",generate(kind,frequency=183,seconds=.52).samples,None
    for seed in (601,733,1201):
        x = _noise(4160,seed)
        x[1:] -= .97*x[:-1]
        yield "control","highpass",0,"none",x/max(abs(x)),None
    # Untuned panel: other formant targets, bandwidths, pitches and noise draws.
    for j,point in enumerate(((621,1557,2780),(385,2075,2950),(430,1040,2260))):
        for f0 in (117,176,238):
            audio,ref = synthesize(point,widths=(85,125,175),f0=f0,seconds=.52)
            yield "extra",str(j),f0,"clean",audio.samples,ref
            for level in (30,20,10):
                x = mix(audio.samples,908321+j*1000+f0,level)
                yield "extra",str(j),f0,str(level),x,ref


def summarize():
    totals = {}
    for group,name,f0,level,x,ref in cases():
        for order in (6,8,10,12):
            fit = analyze_formants(x,FS,order=order)
            detected = np.isfinite(fit.measured).all(1)
            truth = ref.frequencies(fit.times) if ref else None
            for version,track in (("raw",fit.measured),("kalman",fit.states[:,:3])):
                if ref is None and version=="kalman":
                    continue
                for label,pitch in (("ALL",0),(name,f0)):
                    key = group,label,pitch,level,order,version
                    row = totals.setdefault(key,np.zeros(11))
                    row[0] += len(detected)
                    row[1] += detected.sum()
                    if ref:
                        errors = np.abs(track[detected]-truth[detected])
                        row[2] += (errors<=100).all(1).sum()
                        row[3:6] += errors.sum(0)
                        row[6:9] += np.abs(fit.bandwidth[detected]-ref.bandwidths).sum(0)
                        pairs = detected[1:] & detected[:-1]
                        row[9] += pairs.sum()
                        row[10] += np.abs(np.diff(track-truth,axis=0)[pairs]).sum()
    for (group,label,pitch,level,order,version),r in totals.items():
        usable = group!="control"
        errors = [round(v/r[1],3) if usable and r[1] else "" for v in r[3:9]]
        yield dict(group=group,signal=label,f0_hz=pitch or "",snr_db=level,order=order,
                   method=version,frames=int(r[0]),detected=int(r[1]),
                   detection_pct=round(100*r[1]/r[0],2),correct=int(r[2]) if usable else "",
                   within_100_hz_pct=round(100*r[2]/r[0],2) if usable else "",
                   f1_mae=errors[0],f2_mae=errors[1],f3_mae=errors[2],
                   bw1_mae=errors[3],bw2_mae=errors[4],bw3_mae=errors[5],
                   adjacent_pairs=int(r[9]),change_mae_hz=round(r[10]/(3*r[9]),3) if r[9] else "")


if __name__=="__main__":
    rows = list(summarize())
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
