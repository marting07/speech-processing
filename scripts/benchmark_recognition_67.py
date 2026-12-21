"""Development-only comparison of frozen filters before isolated-digit recognition."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from experiments import frozen_digits_67 as digits
from experiments.frozen_digits_67 import LABELS, MODELS, require
from scripts import benchmark_kalman_enhancement as prior
from scripts.benchmark_enhancement import db_ratio, fmt
from scripts.validate_uno_b import write_csv
from signal_lab import adaptive_panel, enhancement_panel as panel
from signal_lab import kalman_enhancement, spectral_subtraction, wiener
from signal_lab.lms import LMS
from signal_lab.nlms import NLMS
from signal_lab.rls import RLS

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "dbe220fbf2919584f8c493e2e4f82a5b1cce203bde99ffd28659ff9d82edd542"
CONTROLS = "1e696e014f88b1d5337c3a7179de5082b25f49c42aa4bd12f695a5a0c8cd713a"
CNN_CONTROL = "fac6cbee14827c45e19c51804fed45d7db651688d0e92bfc76f9758a7ae355bf"
PANELS = {"single": ("direct", "magnitude", "power", "wiener", "kalman"),
          "dual": ("direct", "lms", "nlms", "rls")}
ORIGINAL = ("original", "original", None, "direct")
REJECT = len(LABELS)


def verify():
    prior.verify()
    manifest = ROOT/"docs/recognition_controls_67.sha256"
    require(prior.digest(manifest) == CONTROLS and
            prior.digest(ROOT/"docs/recognition_protocol_67.md") == PROTOCOL, "Changed 6.7 protocol")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        require(prior.digest(ROOT/name) == expected, f"Changed control: {name}")


def filtered(group, mixture, auxiliary):
    yield "direct", mixture
    if group == "single":
        for rule in spectral_subtraction.ORDERS:
            yield rule, spectral_subtraction.subtract(mixture, auxiliary, rule).samples
        yield "wiener", wiener.enhance(mixture, auxiliary).samples
        yield "kalman", kalman_enhancement.enhance(mixture, auxiliary).samples
    else:
        for factory in (LMS, NLMS, RLS):
            yield factory.__name__.lower(), factory().process(mixture, auxiliary).samples


def trials(index, x):
    rms = np.sqrt(np.mean(x*x))
    require(rms > 0, "Silent source")
    for kind in panel.NOISES:
        white_or_colored = panel._unit(len(x), 610001+index, kind)
        calibration = panel._unit(3200, 620001+index, kind)
        ref = panel._unit(len(x), 630001+index, kind)
        propagated = adaptive_panel.propagate(ref)
        propagated /= np.sqrt(np.mean(propagated**2))
        for level in panel.LEVELS:
            scale = rms*10**(-level/20)
            for group, noise, aux in (("single", white_or_colored, scale*calibration),
                                      ("dual", propagated, ref)):
                mix = x+scale*noise
                require(abs(db_ratio(x, mix-x)-level) < 1e-8, "Incorrect added SNR")
                for method, y in filtered(group, mix, aux):
                    require(y.shape == x.shape and np.isfinite(y).all(), "Invalid enhanced audio")
                    yield (group, kind, level, method), y, db_ratio(mix-x, y-x)


def recognize(rec, x, delta=None):
    cut, reason = digits.profile.energy_cut(x)
    pred = (REJECT,)*len(MODELS) if cut is None else rec.predict(digits.features(cut))
    return pred, reason, delta


def start_worker(root, library):
    global recognizers
    recognizers = digits.Recognizers(root, library)


def evaluate(item):
    index, x = item
    return {key: recognize(recognizers, y, change) for key, y, change in trials(index, x)}


def confusion(truth, guesses):
    matrix = np.zeros((10, 11), dtype=int)
    np.add.at(matrix, (truth, guesses), 1)
    return matrix


def scores(matrix):
    correct = matrix.diagonal()
    denom = matrix.sum(axis=1)+matrix[:, :-1].sum(axis=0)
    return int(correct.sum()), np.divide(2*correct, denom, out=np.zeros(10), where=denom > 0).mean()


def check_original(original, truth):
    reasons = Counter(r[1] for r in original)
    matrix = confusion(truth, [r[0][2] for r in original])
    require(reasons == {"accepted": 287, "multiple": 13} and scores(matrix)[0] == 258
            and sha256(matrix.astype("u1").tobytes()).hexdigest() == CNN_CONTROL,
            "Historical CNN validation mismatch")


def summarize(truth, original, results):
    rows, words = [], []
    keys = [ORIGINAL] + [(g, n, db, f) for g, methods in PANELS.items()
                         for n in panel.NOISES for db in panel.LEVELS for f in methods]
    for key in keys:
        group, kind, level, method = key
        sample = original if key == ORIGINAL else [r[key] for r in results]
        direct = original if key == ORIGINAL else [r[group, kind, level, "direct"] for r in results]
        reasons = Counter(r[1] for r in sample)
        delta = np.array([r[2] for r in sample]) if key != ORIGINAL else np.zeros(len(truth))
        for j, model in enumerate(MODELS):
            info = dict(panel=group, noise=kind, snr_db=level, method=method, model=model)
            pred = np.array([r[0][j] for r in sample])
            baseline = np.array([r[0][j] for r in direct])
            matrix = confusion(truth, pred)
            correct, f1 = scores(matrix)
            won = (pred == truth) & (baseline != truth)
            lost = (pred != truth) & (baseline == truth)
            require(correct == (truth == baseline).sum()+won.sum()-lost.sum()
                    and matrix[:, -1].sum() == len(truth)-reasons["accepted"], "Unpaired outcomes")
            rows.append(dict(**info, clips=len(truth), correct=correct, top1=fmt(correct/len(truth)),
                             macro_f1=fmt(f1), gained=won.sum(), lost=lost.sum(),
                             accepted=reasons["accepted"], multiple=reasons["multiple"],
                             none=reasons["none"], short=reasons["short"],
                             median_delta_db=fmt(np.median(delta)) if key != ORIGINAL else "",
                             improved=(delta > 0).sum(), improved_but_lost=(lost & (delta > 0)).sum()))
            for i, label in enumerate(LABELS):
                selected = truth == i
                words.append(dict(**info, word=label, clips=selected.sum(),
                                  gained=won[selected].sum(), lost=lost[selected].sum(),
                                  **dict(zip((*LABELS, "reject"), matrix[i], strict=True))))
    return rows, words


def bootstrap(changes, speakers):
    # Resample speakers, preserving all their clips and paired noise conditions.
    _, index = np.unique(speakers, return_inverse=True)
    count = len(set(speakers))
    draws = np.random.default_rng(670001).integers(count, size=(2000, count))
    totals = np.bincount(index, weights=changes.sum(axis=1))
    sizes = np.bincount(index)*changes.shape[1]
    values = totals[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    return np.percentile(values*100, [2.5, 97.5])


def overview(truth, speakers, results):
    for group, methods in PANELS.items():
        for j, model in enumerate(MODELS):
            def hits(method):
                return np.array([[r[group, kind, level, method][0][j] for kind in panel.NOISES
                                  for level in panel.LEVELS] for r in results]) == truth[:, None]

            baseline = hits("direct")
            for method in methods:
                correct = hits(method)
                change = correct.astype(int)-baseline
                lo, hi = bootstrap(change, speakers)
                yield dict(panel=group, model=model, method=method, trials=correct.size,
                           correct=correct.sum(), top1=fmt(correct.mean()),
                           gained=(change > 0).sum(), lost=(change < 0).sum(),
                           delta_pp=fmt(100*change.mean()), low_pp=fmt(lo), high_pp=fmt(hi))


def run(models, selection, archive, output, workers):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    verify()
    rows = digits.development(selection, digits.metadata(models))
    truth = np.array([LABELS.index(row["label"]) for row in rows])
    speakers = [r["speaker"] for r in rows]
    with digits.compiled_kernel() as kernel:
        rec = digits.Recognizers(models, kernel)
        rec.check(models)
        audio = digits.validation_audio(archive, rows)
        original = [recognize(rec, x) for x in audio]
        check_original(original, truth)
        print("Frozen models and original validation matched.", flush=True)
        results = []
        with ProcessPoolExecutor(max_workers=workers, initializer=start_worker,
                                 initargs=(models, kernel)) as pool:
            for result in pool.map(evaluate, enumerate(audio)):
                results.append(result)
                if len(results) % 50 == 0:
                    print("Completed development clips:", len(results), flush=True)
    metrics, words = summarize(truth, original, results)
    summary = list(overview(truth, speakers, results))
    verify()
    for spec in digits.metadata(models)["artifacts"].values():
        require(prior.digest(models/spec["file"]) == spec["sha256"], "Changed model")
    require(digits.development(selection, digits.metadata(models)) == rows, "Changed cohort")
    output.mkdir(mode=0o700)
    for name, table in (("conditions", metrics), ("words", words), ("summary", summary)):
        write_csv(output/f"recognition_{name}_67.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "selection", "archive", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    run(**vars(parser.parse_args()))
