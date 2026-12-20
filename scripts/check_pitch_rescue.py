"""Second synthetic panel for the spectral rescue. No re-use of stage 3.1 signals."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signal_lab.sources import _noise
from signal_lab.robust_pitch import track_robust
from scripts.benchmark_pitch import metrics, mix

FS = 8000
N = 6400
SEEDS = (8100221, 8100643, 8100823, 8101249, 8102387)


def panel():
    t = np.arange(N)/FS
    for i,f in enumerate((139, 191, 257, 347)):
        phase = 2*np.pi*f*t + .4*np.sin(2*np.pi*4*t)
        x = np.sin(phase)+.55*np.sin(2*phase)+.32*np.sin(3*phase)
        for snr in (-5,0,5):
            for seed in SEEDS:
                yield str(snr),mix(x,seed+10000*i,snr),f
    for seed in SEEDS:
        x = _noise(N,seed+100000)
        for group,sign in (("white",0),("lowpass",1),("highpass",-1)):
            y = x.copy()
            y[1:] += sign*.9*x[:-1]
            yield group,y/max(abs(y)),0


def compare():
    totals = {}
    for level,x,f in panel():
        strict = track_robust(x,FS)
        extra = track_robust(x,FS,spectral=True)
        np.testing.assert_array_equal(strict.estimates[:6],extra.estimates[:6])
        truth = f+1.6*np.cos(2*np.pi*4*strict.centers) if f else np.zeros_like(strict.centers)
        for label,res in (("strict",strict),("spectral",extra)):
            for method,hz in zip(("Voiced","Kalman"),res.estimates[-2:],strict=True):
                key = level,label,method
                totals.setdefault(key,[]).append((truth,hz))
    for (level,label,method),records in totals.items():
        truth,hz = [np.concatenate(a) for a in zip(*records)]
        r = metrics(truth,hz)
        yield dict(level=level,gate=label,method=method,frames=r["frames"],
                   detected=r["detected"],correct=r["correct"],missed=r["missed"],
                   false_alarms=r["false_alarm"],octaves=r["octaves"],
                   accuracy_pct=round(100*r["correct"]/r["voiced"],4) if r["voiced"] else "",
                   false_alarm_pct=round(100*r["false_alarm"]/r["frames"],4) if not r["voiced"] else "")


if __name__ == "__main__":
    rows = list(compare())
    out = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
