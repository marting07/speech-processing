"""Paired spectral accounting for Burg residuals, on synthetic audio only."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_pole_geometry import POINTS, geometry, replication
from signal_lab.formants import durand_kerner
from signal_lab.pole_models import ORDERS, burg, information_scores, prepare
from signal_lab.sources import _noise
from signal_lab.transforms import fft
from signal_lab.vocal_tract import FS, synthesize

NEW_POINTS = ((712, 1360, 2690), (333, 2220, 3090), (482, 932, 2430),
              (473, 1815, 2750), (360, 866, 2360), (587, 1575, 2860))
BANDS = (100, 200, 300)
PARTS = ("mix", "source", "noise", "cross", "transfer", "new_noise", "new_cross")


def components(x, level, seed):
    """Same global gain for source, fitting noise and the independent noise draw."""
    def noise(key):
        y = _noise(len(x), key)
        y -= y.mean()
        return y * (np.sqrt((x@x)/(y@y))*10**(-level/20))

    if level is None:
        return np.stack([x, x, x, x*0, x*0])/max(abs(x))
    a, b = noise(seed), noise(seed+30000000)
    observed = x+a
    return np.stack([observed, x, x+b, a, b])/max(abs(observed))


def dataset(panel):
    replay = panel == "replay"
    points = POINTS if replay else NEW_POINTS
    pitches = (109, 163, 219) if replay else (107, 171, 227)
    widths = (77, 115, 148) if replay else (73, 104, 155)
    old = iter(replication()) if replay else None
    for moving in (False, True):
        for i, start in enumerate(points):
            end = points[(i+1) % len(points)] if moving else start
            for j, pitch in enumerate(pitches):
                audio, ref = synthesize(start, end, widths=widths, seconds=.5, f0=pitch)
                for level in (None, 30, 20, 10):
                    for repeat in range(1 if level is None else 4):
                        base = 9200003 if replay else 15000017
                        seed = base + 100000*int(moving) + 10000*i + 100*j + 11*repeat
                        group = "glide" if moving else "static"
                        key = group, str(i), pitch, str(level or "clean")
                        signals = components(audio.samples, level, seed)
                        if replay:
                            *labels, x, original = next(old)
                            if tuple(labels) != key or original != ref:
                                raise ValueError("Replay metadata changed")
                            np.testing.assert_array_equal(signals[0], x)
                        yield group, key[-1], i, signals, ref


def residual(frames, coefficients):
    """Heed the common support used for every MDL score, not just the last p lags."""
    n = frames.shape[-1] - max(ORDERS)
    e = frames[..., -n:].copy()
    for j in range(1, coefficients.shape[1]):
        e += frames[..., -n-j:-j]*coefficients[:, j:j+1]
    return e


def periodogram(e):
    """One-sided complex amplitudes with Parseval mean-square normalization."""
    n = e.shape[-1]
    amplitude = fft(e)[..., :n//2+1]/n
    amplitude[..., 1:(n+1)//2] *= np.sqrt(2)
    return amplitude


def spectra(frames, coefficients):
    e = residual(frames, coefficients)
    mixed, source, transfer, noise, new_noise = periodogram(e)
    power = np.stack([abs(mixed)**2, abs(source)**2, abs(noise)**2,
                      2*(source*noise.conj()).real, abs(transfer)**2,
                      abs(new_noise)**2, 2*(source*new_noise.conj()).real])
    np.testing.assert_allclose(power[[0,1,4,2,5]].sum(-1), (e**2).mean(-1),
                               rtol=1e-10, atol=1e-17)
    # Opposite components can cancel to zero even when their individual powers are large.
    for total, noise, cross in ((0,2,3), (4,5,6)):
        scale = (power[1]+power[noise]).max()
        np.testing.assert_allclose(power[total], power[1]+power[noise]+power[cross],
                                   rtol=1e-9, atol=64*np.finfo(float).eps*scale)
    return power


def analyze(signals, ref):
    panel = prepare(signals[0], FS)
    use = panel.periodic
    if not use.any():
        return None
    fit = panel.frames[use]
    coeff = dict(burg(fit))
    scores = information_scores(fit, coeff)["MDL"]
    order = np.array(ORDERS)[scores.argmin(axis=1)]
    # Never re-gate the paired components or refit on transfer samples.
    frames = np.stack([fit]+[prepare(x, FS).frames[use] for x in signals[1:]])
    power = np.stack([spectra(frames, coeff[p]) for p in (8, 10)])
    total = power[:, 0].sum(-1)
    n = fit.shape[1] - max(ORDERS)
    delta = scores[:, ORDERS.index(10)] - scores[:, ORDERS.index(8)]
    np.testing.assert_allclose(n*np.log(total[1]/total[0])+2*np.log(n), delta, atol=1e-9)
    target = ref.frequencies(panel.times[use])[:, 2]
    data = dict(order=order, reduction=100*(1-total[1]/total[0]))
    for p in (8, 10):
        z = durand_kerner(coeff[p])
        if not np.isfinite(z).all():
            raise ValueError("Unresolved polynomial")
        data[f"near{p}"] = geometry(z, target, panel.magnitude[use])["near"]

    # All components share the total fitting-mixture E8 denominator in each frame.
    power *= (100/total[0])[None, None, :, None]
    grid = np.arange(n//2+1)*FS/n
    distance = grid[None, :] - target[:, None]
    for width in BANDS:
        inside = abs(distance) <= width
        low = distance < -width
        # Rows are frames. Axes after the frame: order, component, region.
        inner = (power*inside).sum(-1)
        outer = power.sum(-1)-inner
        lower = (power[:,0]*low).sum(-1)
        data[width] = np.stack([inner, outer], axis=-1).transpose(2,0,1,3)
        data[f"below{width}"] = lower[0]-lower[1]
    return data


def subsets(d):
    ten = d["order"] == 10
    lost = d["near8"] & ~d["near10"]
    yield "eligible", d["order"] > 0
    yield "lost", lost
    yield "chosen10", ten
    yield "chosen10_lost", ten & lost
    yield "chosen10_both", ten & d["near8"] & d["near10"]
    yield "chosen10_gained", ten & ~d["near8"] & d["near10"]
    yield "chosen10_neither", ten & ~d["near8"] & ~d["near10"]
    for i in np.unique(d["point"]):
        yield f"loss_target_{i}", ten & lost & (d["point"] == i)


def describe(d, mask, width):
    a, b = d[width][mask].transpose(1,0,2,3)
    gain = a-b
    fit, transfer = gain[:,0], gain[:,4]
    clips = d["clip"][mask]
    tradeoff = (fit.sum(1)>0) & (fit[:,0]<0)
    repeated = (transfer.sum(1)>0) & (transfer[:,0]<0)
    row = dict(frames=len(a), clips=len(np.unique(clips)),
               inside_increases=int((fit[:,0]<0).sum()),
               total_down_inside_up=int(tradeoff.sum()),
               transfer_tradeoff=int(repeated.sum()),
               both_tradeoff=int((tradeoff & repeated).sum()),
               clips_majority=int(sum(2*tradeoff[clips==c].sum() > (clips==c).sum()
                                      for c in np.unique(clips))),
               transfer_down=int((transfer.sum(1)>0).sum()),
               transfer_inside_up=int((transfer[:,0]<0).sum()))
    def mean(x):
        return round(float(x.mean()), 6) if len(x) else ""

    row["median_total"] = round(float(np.median(d["reduction"][mask])),4) if len(a) else ""
    row["below"] = mean(d[f"below{width}"][mask])
    row["above"] = mean(fit[:,1]-d[f"below{width}"][mask])
    for region, k in (("in",0), ("out",1)):
        row["p8_"+region] = mean(a[:,0,k])
        row["p10_"+region] = mean(b[:,0,k])
        for j, name in enumerate(PARTS):
            row[name+"_"+region] = mean(gain[:,j,k])
    return row


def summarize(panel):
    groups = defaultdict(list)
    for clip, (group, level, point, signals, ref) in enumerate(dataset(panel)):
        data = analyze(signals, ref)
        if data is not None:
            n = len(data["order"])
            data.update(clip=np.full(n,clip), point=np.full(n,point))
            groups[group, level].append(data)
    for (group, level), clips in groups.items():
        d = {k:np.concatenate([c[k] for c in clips]) for k in clips[0]}
        for label, mask in subsets(d):
            for width in BANDS:
                yield dict(group=group, snr=level, subset=label, half_hz=width,
                           **describe(d, mask, width))


def check_replay(rows):
    with (ROOT/"docs/lpc_geometry_replication.csv").open() as stream:
        old = {(r["group"],r["snr"],r["subset"]):r for r in csv.DictReader(stream)}
    checked = 0
    for r in rows:
        if r["half_hz"] != BANDS[0] or r["subset"].startswith("loss_target"):
            continue
        previous = old[r["group"],r["snr"],r["subset"]]
        if (int(previous["frames"]) != r["frames"] or int(previous["clips"]) != r["clips"]
                or previous["reduction_pct"] != str(r["median_total"])):
            raise ValueError(f"Counts or residual gain changed: {r['group']} {r['snr']} {r['subset']}")
        checked += 1
    if checked != 56:
        raise ValueError("Incomplete comparison with pole geometry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("replay","new"))
    args = parser.parse_args()
    rows = list(summarize(args.panel))
    if args.panel == "replay":
        check_replay(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
