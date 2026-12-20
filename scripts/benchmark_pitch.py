"""Deterministic synthetic benchmark. No files, microphones or training inputs."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signal_lab.pitch import METHODS, track
from signal_lab.sources import _noise

FS = 8000
LENGTH = 4000
SNR = (None, 30, 20, 15, 10, 5, 0, -5)
SEEDS = (1009, 2027, 3037, 4051, 5059)


def signals():
    t = np.arange(LENGTH)/FS
    for freq in (90, 127, 203, 293, 417):
        for kind, partials in (("sine", (1,)), ("harmonics", range(1,7))):
            x = sum(np.sin(2*np.pi*k*freq*t+.31*k)/k for k in partials)
            yield f"{kind}_{freq}", x, lambda u, f=freq: np.full_like(u,f)
    for freq in (127, 203):
        x = sum(np.sin(2*np.pi*k*freq*t+.27*k)/k for k in range(2,7))
        yield f"missing_{freq}", x, lambda u, f=freq: np.full_like(u,f)
    for start, end in ((110,320),(320,110)):
        slope = (end-start)/t[-1]
        phase = 2*np.pi*(start*t+.5*slope*t*t)
        x = sum(np.sin(k*phase)/k for k in range(1,6))
        yield f"sweep_{start}_{end}", x, lambda u, f=start, m=slope: f+m*u
    # Instantaneous F0 is the derivative of phase in cycles.
    phase = 2*np.pi*200*t - (15/5)*np.cos(2*np.pi*5*t)
    yield "vibrato", sum(np.sin(k*phase)/k for k in range(1,6)), lambda u: 200+15*np.sin(2*np.pi*5*u)


def mix(x, seed, snr):
    if snr is None:
        return x/np.max(np.abs(x))
    noise = _noise(len(x),seed)
    noise -= noise.mean()
    noise *= np.sqrt((x@x)/(noise@noise))*10**(-snr/20)
    if abs(10*np.log10((x@x)/(noise@noise))-snr) > 1e-9:
        raise ArithmeticError("SNR mismatch")
    y = x+noise
    return y/np.max(np.abs(y))


def metrics(truth, prediction):
    """Counts on all frames; Hz, percent and octave errors on jointly voiced frames."""
    voiced = truth > 0
    detected = np.isfinite(prediction)
    valid = voiced & detected
    ratio = prediction[valid]/truth[valid]
    within = np.abs(ratio-1) <= .05
    octaves = np.abs(np.abs(1200*np.log2(ratio))-1200) <= 100
    return dict(frames=len(truth), voiced=int(voiced.sum()), detected=int(detected.sum()),
                correct=int(within.sum()), missed=int((voiced & ~detected).sum()),
                false_alarm=int((~voiced & detected).sum()), octaves=int(octaves.sum()),
                abs_hz=float(np.abs(prediction[valid]-truth[valid]).sum()),
                abs_pct=float(100*np.abs(ratio-1).sum()))


def trials(seeds=SEEDS):
    for i,(name,x,reference) in enumerate(signals()):
        for snr in SNR:
            for seed in ((0,) if snr is None else seeds):
                key = seed+10000*i if seed else 0
                result = track(mix(x,key,snr),FS)
                yield name, "clean" if snr is None else str(snr), key, reference(result.centers), result.hz
    # An unvoiced control has no meaningful signal-to-noise ratio.
    for kind in ("silence","white","highpass"):
        for seed in ((0,) if kind=="silence" else seeds):
            key = seed+300000 if seed else 0
            x = np.zeros(LENGTH) if not key else _noise(LENGTH,key)
            if kind == "highpass":
                x[1:] -= .97*x[:-1]
            result = track(x/max(1,np.max(np.abs(x))),FS)
            yield kind, "unvoiced", key, np.zeros_like(result.centers), result.hz


def summarize(seeds=SEEDS):
    totals = {}
    for name,level,seed,truth,hz in trials(seeds):
        for method,values in zip(METHODS,hz,strict=True):
            counts = metrics(truth,values)
            for group in ("ALL",name):
                row = totals.setdefault((level,group,method),{})
                for key,value in counts.items():
                    row[key] = row.get(key,0)+value
    for (level,group,method),r in totals.items():
        pos = r["voiced"]
        neg = r["frames"]-pos
        paired = pos-r["missed"]
        yield dict(level=level,signal=group,method=method,frames=r["frames"],
                   detected=r["detected"],within_5pct=r["correct"],missed=r["missed"],
                   false_alarms=r["false_alarm"],octaves=r["octaves"],
                   accuracy_pct=round(100*r["correct"]/pos,4) if pos else "",
                   coverage_pct=round(100*paired/pos,4) if pos else "",
                   mae_hz=round(r["abs_hz"]/paired,4) if paired else "",
                   mape_pct=round(r["abs_pct"]/paired,4) if paired else "",
                   octave_pct=round(100*r["octaves"]/paired,4) if paired else "",
                   false_alarm_pct=round(100*r["false_alarm"]/neg,4) if neg else "")


if __name__ == "__main__":
    rows = list(summarize())
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
