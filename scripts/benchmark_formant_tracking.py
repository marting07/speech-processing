"""4.5: paired aggregate metrics for synthetic trajectories and development nuclei."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_pitch import mix
from scripts.validate_uno_b import write_csv
from scripts.vowel_agreement import consensus, review
from scripts.vowel_plates import cohort, fingerprint
from signal_lab.formant_tracking import track
from signal_lab.vocal_tract import FS, VOWELS, synthesize
from signal_lab.vowel_space import token

LOCK = "70bc12c96c20c6277fef5f3b440c1ffbfe5792ed5f05f29c7c222e3be9c273aa"
METHODS = ("local", "measured", "smoothed", "fusion")


def synthetic():
    points = list(VOWELS.values())
    for moving in (False, True):
        for i, start in enumerate(points):
            end = points[(i+1) % len(points)] if moving else start
            for j, pitch in enumerate((113, 159, 217)):
                audio, ref = synthesize(start, end, seconds=.5, f0=pitch)
                for snr in (None, 30, 20, 10):
                    for rep in range(1 if snr is None else 2):
                        seed = 450001 + moving*10000 + i*1000 + j*100 + (snr or 0) + rep
                        yield ("glide" if moving else "hold", str(snr or "clean"),
                               mix(audio.samples, seed, snr), ref)


def development(folder):
    lock = (folder/"lock.json").read_bytes()
    if sha256(lock).hexdigest() != LOCK:
        raise ValueError("Changed 4.3.1 lock")
    cases = list(cohort())
    a, b, current = review(folder/"a.csv", folder/"b.csv", fingerprint(cases),
                           {key for key, _, _ in cases})
    if current != json.loads(lock):
        raise ValueError("Changed development panel or readings")
    for key, _, x in cases:
        yield x, consensus(a[key], b[key])


def trajectories(fit):
    expected = np.isfinite(fit.measured).all(1)
    for method in METHODS:
        values = getattr(fit, method)
        if not np.array_equal(np.isfinite(values).all(1), expected):
            raise ValueError("Unpaired formant trajectories")
        yield method, values


def scores(dataset):
    groups = defaultdict(list)
    for kind, snr, x, ref in dataset:
        fit = track(x)
        truth = ref.frequencies(fit.times) if ref else None
        for method, values in trajectories(fit):
            valid = np.isfinite(values).all(1)
            jumps = (abs(np.diff(values, axis=0)) > 350).any(1)
            groups[kind, snr, method].append((len(valid), int(valid.sum()),
                int((valid[1:] & valid[:-1]).sum()), int(jumps.sum()),
                abs(values[valid]-truth[valid]) if ref else None))
    for (kind, snr, method), items in groups.items():
        n, ok, adjacent, jumps = (sum(row[k] for row in items) for k in range(4))
        err = np.vstack([row[4] for row in items]) if items[0][4] is not None else None
        yield dict(group=kind, snr=snr, method=method, clips=len(items), frames=n, detected=ok,
                   adjacent=adjacent, jumps=jumps,
                   joint100=int((err <= 100).all(1).sum()) if err is not None else None,
                   **{f"mae_f{k+1}": round(float(err[:, k].mean()), 3)
                      if err is not None and ok else None for k in range(3)})


def nuclei(dataset):
    errors = defaultdict(list)
    counts = np.zeros(3, int)
    for x, ref in dataset:
        fit = track(x)
        if ref is None:
            continue
        starts = np.rint(fit.times*FS-119.5).astype(int)
        inside = (starts >= ref.start*8) & (starts+240 <= ref.end*8)
        counts += [v is not None for v in ref.hz]
        for method, values in trajectories(fit):
            hz = token(values[inside])
            if hz is not None:
                for k, target in enumerate(ref.hz):
                    if target is not None:
                        errors[method, k].append(abs(hz[k]-target))
    for method in METHODS:
        for k, count in enumerate(counts):
            err = errors[method, k]
            yield dict(method=method, formant=k+1, references=int(count), measured=len(err),
                       mae_hz=round(float(np.mean(err)), 3) if err else None,
                       median_hz=round(float(np.median(err)), 3) if err else None,
                       within100=sum(v <= 100 for v in err))


def run(output, synthetic_only=False):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    output.mkdir(mode=0o700)
    write_csv(output/"synthetic.csv", list(scores(synthetic())))
    if not synthetic_only:
        data = list(development(ROOT/"trained_models/private_vowels_431"))
        write_csv(output/"development.csv",
                  list(scores(("dev", "original", x, None) for x, _ in data)))
        write_csv(output/"nuclei.csv", list(nuclei(data)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--synthetic-only", action="store_true")
    run(**vars(parser.parse_args()))
