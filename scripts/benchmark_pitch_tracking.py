"""Stage 3.1: paired synthetic measurements, separate from the original pitch CSV."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signal_lab.robust_pitch import ESTIMATORS, WINDOWS_MS, track_robust
from signal_lab.sources import _noise
from scripts.benchmark_pitch import SEEDS, signals, mix, metrics

FS = 8000
N = 4480
NEW_SEEDS = (1117, 2861, 7393)
LEVELS = (None, 20, 10, 5, 0, -5)


def aligned(x, ms):
    """Identical reference centers and filter warm-up at all four durations."""
    trim = (60-ms)*FS//2000
    result = track_robust(x[trim:len(x)-trim], FS, ms)
    centers = result.centers + trim/FS
    expected = (np.arange(0,len(x)-480+1,80)+239.5)/FS
    np.testing.assert_allclose(centers, expected, rtol=0, atol=1e-12)
    return result, expected


def examples():
    t = np.arange(N)/FS
    for f in (113, 187, 271, 391):
        x = sum(np.sin(2*np.pi*k*f*t+.17*k)/k for k in range(1,8))
        yield "main", f"harm_{f}", x, lambda u, f=f: np.full_like(u,f)
    yield "main", "sine", np.sin(2*np.pi*163*t), lambda u: np.full_like(u,163)
    x = sum(np.sin(2*np.pi*k*231*t)/k for k in range(2,8))
    yield "main", "missing", x, lambda u: np.full_like(u,231)
    for start, slope in ((121,450),(385,-450)):
        phase = 2*np.pi*(start*t+slope*t*t/2)
        x = np.sin(phase)+.45*np.sin(2*phase)
        yield "main", f"sweep_{start}", x, lambda u,f=start,m=slope: f+m*u
    phase = 2*np.pi*242*t-3*np.cos(2*np.pi*6*t)
    x = np.sin(phase)+.5*np.sin(2*phase)
    yield "main", "vibrato", x, lambda u: 242+18*np.sin(2*np.pi*6*u)
    # Step and interrupted signals are scored separately, including mixed frames.
    step = .28
    phase = 2*np.pi*(159*t+148*np.maximum(t-step,0))
    yield "step", "jump", np.sin(phase), lambda u: np.where(u<step,159.,307.)
    def burst(u):
        return np.where((u>=.09)&(u<.23),178.,np.where((u>=.34)&(u<.48),264.,0.))
    yield "mixed", "bursts", np.sin(2*np.pi*burst(t)*t), burst
    yield "low", "low_87", np.sin(2*np.pi*87*t), lambda u: np.full_like(u,87)


def controls():
    yield "silence", np.zeros(N)
    for seed in NEW_SEEDS:
        x = _noise(N,800000+seed)
        yield "white", x
        for key, sign in (("highpass",-1),("lowpass",1)):
            y = x.copy()
            y[1:] += sign*.97*x[:-1]
            yield key, y


def observations():
    # Mechanism check: replay only synthetic 5 dB frames from the earlier protocol.
    for i,(_,x,ref) in enumerate(signals()):
        for seed in SEEDS:
            r = track_robust(mix(x,seed+10000*i,5),FS)
            truth = ref(r.centers)
            for name,mask in (("first",~r.fallback),("fallback",r.fallback)):
                # Preserve original indices; a branch change interrupts derivative pairs.
                yield "diagnosis",name,30,"5",np.where(mask,truth,np.nan),r.estimates
    for i,(group,name,x,ref) in enumerate(examples()):
        for snr in LEVELS:
            for seed in ((0,) if snr is None else NEW_SEEDS):
                y = mix(x,500000+10000*i+seed,snr)
                for ms in WINDOWS_MS:
                    r,t = aligned(y,ms)
                    yield group,name,ms,"clean" if snr is None else str(snr),ref(t),r.estimates
    for name,x in controls():
        for ms in WINDOWS_MS:
            r,t = aligned(x,ms)
            yield "control",name,ms,"none",np.zeros_like(t),r.estimates


def pct(count, total):
    return round(100*count/total,4) if total else ""


def summarize():
    totals = {}
    for group,name,ms,level,truth,estimates in observations():
        for method,hz in zip(ESTIMATORS,estimates,strict=True):
            included = np.isfinite(truth)
            counts = metrics(truth[included],hz[included])
            both = (truth>0)&np.isfinite(hz)
            consecutive = both[:-1]&both[1:]
            counts["pairs"] = int(consecutive.sum())
            counts["change_error"] = float(np.abs(np.diff(hz-truth)[consecutive]).sum())
            for label in ("ALL",name):
                sums = totals.setdefault((group,label,ms,level,method),{})
                for k,v in counts.items():
                    sums[k] = sums.get(k,0)+v
    for (group,label,ms,level,method),r in totals.items():
        pos = r["voiced"]
        neg = r["frames"]-pos
        hit = pos-r["missed"]
        yield dict(group=group,signal=label,window_ms=ms,snr_db=level,method=method,
                   voiced=pos,unvoiced=neg,correct=r["correct"],missed=r["missed"],
                   false_alarms=r["false_alarm"],octaves=r["octaves"],
                   accuracy_pct=pct(r["correct"],pos),coverage_pct=pct(hit,pos),
                   false_alarm_pct=pct(r["false_alarm"],neg),octave_pct=pct(r["octaves"],hit),
                   mae_hz=round(r["abs_hz"]/hit,4) if hit else "",
                   mape_pct=round(r["abs_pct"]/hit,4) if hit else "",
                   pairs=r["pairs"],change_mae_hz=round(r["change_error"]/r["pairs"],4)
                   if r["pairs"] else "")


if __name__ == "__main__":
    rows = list(summarize())
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
