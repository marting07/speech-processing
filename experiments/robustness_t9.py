"""Paired noise and speaker diagnostics on the pinned development cohort."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from experiments import hmm_normalization_t72 as prior
from experiments.dtw_representation_t71 import TRAIN_COUNTS
from experiments import isolated_comparison_t7 as bench
from experiments import transformer_development as dev
from experiments.frozen_digits_67 import LABELS, require
from signal_lab import enhancement_panel as panel

CMN = "continuous_cmn"
FAMILIES = ("transformer_log_mel", "transformer_mfcc", "temporal", "cnn2d", "discrete",
            "continuous", CMN)
T72 = "7c1a95b290e1d40ac997805fbc57205a60ee2b906848c717795b957051e200bd"


def references():
    def read(name, digest):
        payload = (prior.DOCS/"recognition"/name).read_bytes()
        require(sha256(payload).hexdigest() == digest, "Changed baseline")
        return json.loads(payload)

    trials = read("transformer_t7_results.json", prior.BASELINE)["results"]
    refs = {(r["name"], r["seed"]): r["confusion"] for r in trials if r["name"] in FAMILIES}
    rows = read("transformer_t72_results.json", T72)["trials"]
    cmn, = [r for r in rows if (r["family"], r["profile"], r["channels"]) == ("continuous", "t7", 13)]
    refs[CMN, None] = cmn["scores"]["cmn"]["confusion"]
    require(len(refs) == 17, "Incomplete model panel")
    return refs


def mixtures(wave, index):
    rms = np.sqrt(np.mean(wave**2))
    require(np.isfinite(rms) and rms > 0, "Invalid source power")
    for kind in panel.NOISES:
        unit = panel._unit(len(wave), 610001+index, kind)
        for db in panel.LEVELS:
            noise = unit*(rms*10**(-db/20))
            actual = 10*np.log10(np.mean(wave**2)/np.mean(noise**2))
            require(abs(actual-db) < 1e-8, "Invalid added SNR")
            yield f"{kind}_{db}", wave+noise


def cuts(wave, index):
    original, _ = dev.corpus.profile.energy_cut(wave)
    yield "original", original
    if original is not None:
        # Energy-v1 returns a contiguous view. Recover the exact sample offset, not a value match.
        require(wave.flags.c_contiguous and original.flags.c_contiguous
                and np.shares_memory(wave, original), "Expected original crop view")
        start = (original.ctypes.data-wave.ctypes.data)//wave.itemsize
        stop = start+len(original)
        require(0 <= start < stop <= len(wave), "Invalid crop")
    for key, mixture in mixtures(wave, index):
        yield "fixed_"+key, None if original is None else mixture[start:stop]
        yield "redetect_"+key, dev.corpus.profile.energy_cut(mixture)[0]


def prepare(waves):
    panels = {}
    for i, wave in enumerate(waves):
        for key, cut in cuts(wave, i):
            indices, pairs = panels.setdefault(key, ([], []))
            if cut is not None:
                indices.append(i)
                pairs.append(dev.features(cut))
    return {key: (np.array(indices, dtype=int), pairs) for key, (indices, pairs) in panels.items()}


def speaker_stats(delta, groups):
    counts = np.bincount(groups)
    require(np.all(counts > 0), "Noncompact speaker groups")
    changes = np.bincount(groups, weights=delta)/counts
    return dict(mean=float(changes.mean()), std=float(changes.std()),
                improved=int((changes > 0).sum()), tied=int((changes == 0).sum()),
                worsened=int((changes < 0).sum()))


def compare(truth, groups, predictions, reference):
    results, hits = {}, {}
    for key, (indices, guesses) in predictions.items():
        require(len(indices) == len(guesses) and all(0 <= g < 10 for g in guesses),
                "Invalid classifier output")
        hits[key], results[key] = dev.score(truth, indices, guesses)
    require(results["original"]["confusion"] == reference, "Baseline mismatch")
    for key, result in results.items():
        if key == "original":
            continue
        delta = hits[key].astype(int)-hits["original"]
        result.update(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                      speakers=speaker_stats(delta, groups))
        if key.startswith("redetect_"):
            fixed = hits[key.replace("redetect_", "fixed_")]
            result.update(vs_fixed_gained=int((~fixed & hits[key]).sum()),
                          vs_fixed_lost=int((fixed & ~hits[key]).sum()))
    return results


def evaluate(name, seed, train, labels, panels, truth, groups, reference):
    channel = 0 if name in ("temporal", "cnn2d", "transformer_log_mel") else 1
    refs = [p[channel] for p in train]
    queries = [p[channel] for _, pairs in panels.values() for p in pairs]
    if name == CMN:
        refs, queries = ([x-x.mean(axis=0) for x in role] for role in (refs, queries))
    else:
        refs, queries = dev.normalize(refs, queries)
    if name in ("discrete", "continuous", CMN):
        predict, _ = bench.markov(refs, labels, seed)
    else:
        predict, _ = bench.neural(name, refs, labels, seed, dev.batches(len(refs), seed))
    iterator = iter(queries)
    predictions = {key: (indices, [predict(next(iterator)) for _ in indices])
                   for key, (indices, _) in panels.items()}
    return dict(name=name, seed=seed, scores=compare(truth, groups, predictions, reference))


def run(models, plan, archive):
    references_by_model = references()
    train, valid = dev.selection(plan, dev.corpus.metadata(models))
    waves = dev.corpus.validation_audio(archive, train+valid)
    x, kept = dev.extract(waves[:len(train)])
    labels = np.array([LABELS.index(row["label"]) for row in train])[kept]
    truth = np.array([LABELS.index(row["label"]) for row in valid])
    _, groups = np.unique([row["speaker"] for row in valid], return_inverse=True)
    panels = prepare(waves[len(train):])
    initial = panels["original"][0]
    require(np.bincount(labels).tolist() == TRAIN_COUNTS
            and len(initial) == 287 and len(panels) == 13, "Unexpected cohort")
    segmentation = {}
    for key, (indices, _) in panels.items():
        if key.startswith("fixed_"):
            require(np.array_equal(indices, initial), "Fixed crop mismatch")
        if key.startswith("redetect_"):
            segmentation[key] = dict(accepted=len(indices), recovered=len(np.setdiff1d(indices, initial)),
                                     lost=len(np.setdiff1d(initial, indices)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(evaluate, name, seed, x, labels, panels, truth, groups, reference)
                for (name, seed), reference in references_by_model.items()]
        trials = [job.result() for job in jobs]
    return dict(labels=LABELS, segmentation=segmentation, trials=trials,
                speakers_by_clip_count=np.bincount(np.bincount(groups)).tolist())
