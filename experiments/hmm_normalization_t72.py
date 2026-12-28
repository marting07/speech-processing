"""T.7.2: paired normalization audit for the two T.7 HMM families."""
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from experiments import dtw_representation_t71 as prior
from experiments import isolated_comparison_t7 as bench
from experiments import transformer_development as dev
from experiments.frozen_digits_67 import LABELS, require
from speech_processing.recognition.persisted_hmm import query_persisted_hmm

DOCS = Path(__file__).resolve().parents[1]/"docs"
BASELINE = "71256d53aa0e65172ccdd73d017b416fdcf591b126d491b14a5d57e07b873d9c"
SEEDS = (None, 17, 29, 47)
MODES = ("train", "raw", "cmn")


def prepare(train, validation, channels, mode):
    # T.7.1 pads to 15 solely for the DTW kernel. Keep native dimensions here.
    roles = prior.transform(train, validation, channels, mode)
    return tuple([np.ascontiguousarray(row[:, :channels]) for row in role] for role in roles)


def predict_grid(train, validation, labels, seed, channels):
    outputs = {}
    for mode in MODES:
        refs, queries = prepare(train, validation, channels, mode)
        predict, _ = bench.markov(refs, labels, seed)
        outputs[mode] = np.array([predict(q) for q in queries], dtype=int)
    return outputs


def frozen(models, metadata, queries):
    spec = metadata["artifacts"]["hmm_continuous"]
    payload = (models/spec["file"]).read_bytes()
    require(sha256(payload).hexdigest() == spec["sha256"], "Changed continuous bank")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        states = {word: {k: data[f"{k}_{i}"] for k in ("pi", "a", "mu", "var")}
                  for i, word in enumerate(LABELS)}
    bundle = dict(version=1, model_type="continuous", feature_type="mfcc",
                  extraction_config=metadata["mfcc_profile"], models=states)
    predictions = []
    for x in queries:
        winner, _, ranks = query_persisted_hmm(bundle, x-x.mean(axis=0))
        require(len(ranks) == 10, "Incomplete historical ranking")
        predictions.append(LABELS.index(winner))
    return np.array(predictions)


def summarize(outputs, accepted, truth):
    scores, hits, contrasts = {}, {}, {}
    for mode in MODES:
        guesses = outputs[mode]
        require(guesses.shape == accepted.shape and guesses.dtype.kind in "iu"
                and np.all((0 <= guesses) & (guesses < 10)), "Invalid decisions")
        hits[mode], scores[mode] = dev.score(truth, accepted, guesses)
    for a, b in (("train", "cmn"), ("train", "raw"), ("raw", "cmn")):
        counts = prior.paired(truth, hits[a], hits[b])
        changed = truth[accepted[outputs[a] != outputs[b]]]
        counts["changed"] = np.bincount(changed, minlength=10).tolist()
        contrasts[a+"->"+b] = counts
    return dict(scores=scores, contrasts=contrasts)


def controls():
    payload = (DOCS/"recognition/transformer_t7_results.json").read_bytes()
    require(sha256(payload).hexdigest() == BASELINE, "Changed T.7 report")
    reference = {row["seed"]: row["confusion"] for row in json.loads(payload)["results"]
                 if row["name"] in ("continuous", "discrete")}
    require(set(reference) == set(SEEDS), "Missing T.7 references")
    with (DOCS/"recognition_words_67.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["panel"] == "original"
                and r["model"] == "hmm_continuous" and r["method"] == "direct"]
    require(tuple(r["word"] for r in rows) == LABELS, "Missing historical classes")
    return reference, [[int(r[k]) for k in (*LABELS, "reject")] for r in rows]


def run(models, plan, archive):
    reference, historical = controls()
    metadata = dev.corpus.metadata(models)
    train, validation = dev.selection(plan, metadata)
    waves = dev.corpus.validation_audio(archive, train+validation)
    x, kept = prior.extract(waves[:len(train)])
    y, accepted = prior.extract(waves[len(train):])
    labels = np.array([LABELS.index(row["label"]) for row in train])[kept]
    truth = np.array([LABELS.index(row["label"]) for row in validation])
    require(np.bincount(labels, minlength=10).tolist() == prior.TRAIN_COUNTS and len(accepted) == 287,
            "Changed cohort")
    _, control = dev.score(truth, accepted, frozen(models, metadata, y["v2"]))
    require(control["confusion"] == historical, "Historical HMM mismatch")
    trials = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {(profile, channels, seed): pool.submit(
            predict_grid, x[profile], y[profile], labels, seed, channels)
            for profile in ("t7", "v2") for channels in (13, 15) for seed in SEEDS}
        for (profile, channels, seed), job in jobs.items():
            row = summarize(job.result(), accepted, truth)
            if profile == "t7" and channels == 13:
                require(row["scores"]["train"]["confusion"] == reference[seed], "T.7 HMM mismatch")
            trials.append(dict(profile=profile, channels=channels, seed=seed,
                               family="continuous" if seed is None else "discrete", **row))
    return dict(labels=LABELS, frozen_67=control, trials=trials)
