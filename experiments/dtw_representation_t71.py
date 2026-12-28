"""Paired T.7.1 acoustic audit on pinned development data only."""
import csv
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
from pathlib import Path

import numpy as np

from experiments import transformer_development as dev
from experiments.frozen_digits_67 import LABELS, require
from signal_lab.transforms import dct

T7_MATRIX = "666c79883be181fe47321d973f888a82c25e4fe06a957a06aa0a435857e93f18"
TRAIN_COUNTS = [149, 144, 150, 147, 149, 149, 151, 152, 148, 150]
GRID = tuple(product(("t7", "v2"), (13, 15), ("train", "raw", "cmn")))
BRIDGE = ("t7_13_train", "t7_13_cmn", "t7_15_cmn", "v2_15_cmn", "frozen_67")


def extract(waves):
    views = {"t7": [], "v2": []}
    kept = []
    for i, wave in enumerate(waves):
        cut, _ = dev.corpus.profile.energy_cut(wave)
        if cut is None:
            continue
        mel, _ = dev.features(cut)
        views["t7"].append(dct(mel)[:, :15].copy())
        views["v2"].append(dev.corpus.features(cut).astype(np.float64))
        kept.append(i)
    return views, np.array(kept, dtype=int)


def transform(train, valid, channels, mode):
    require(channels in (13, 15) and mode in ("raw", "cmn", "train"), "Unknown condition")
    roles = tuple([x[:, :channels] for x in role] for role in (train, valid))
    if mode == "train":
        roles = dev.normalize(*roles)
    elif mode == "cmn":
        roles = tuple([x-x.mean(axis=0) for x in role] for role in roles)
    if channels == 13:
        roles = tuple([np.pad(x, ((0, 0), (0, 2))) for x in role] for role in roles)
    return roles


def frozen_index(models, metadata, library):
    spec = metadata["artifacts"]["dtw"]
    payload = (models/spec["file"]).read_bytes()
    require(sha256(payload).hexdigest() == spec["sha256"], "Changed DTW bank")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        index = dev.corpus.ExactDTW(library, **data)
    require(len(index.refs) == 1600, "Unexpected bank size")
    return index


def check_controls(scores):
    matrix = scores[BRIDGE[0]]["confusion"]
    require(sha256(bytes(sum(matrix, []))).hexdigest() == T7_MATRIX, "T.7 DTW mismatch")
    path = Path(__file__).resolve().parents[1]/"docs/recognition_words_67.csv"
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["panel"] == "original"
                and r["model"] == "dtw" and r["method"] == "direct"]
    expected = [[int(row[k]) for k in (*LABELS, "reject")] for row in rows]
    require(tuple(r["word"] for r in rows) == LABELS and
            scores[BRIDGE[-1]]["confusion"] == expected, "6.7 DTW mismatch")


def paired(truth, before, after):
    def counts(mask):
        return np.bincount(truth[mask], minlength=10).tolist()

    return dict(gained=counts(~before & after), lost=counts(before & ~after))


def contrasts(truth, hits):
    pairs = []
    for a, b in combinations(GRID, 2):
        if sum(x != y for x, y in zip(a, b)) == 1:
            pairs.append(("_".join(map(str, a)), "_".join(map(str, b))))
    pairs.append(BRIDGE[-2:])
    return {a+"->"+b: paired(truth, hits[a], hits[b]) for a, b in pairs}


def run(models, plan, archive):
    metadata = dev.corpus.metadata(models)
    train, validation = dev.selection(plan, metadata)
    waves = dev.corpus.validation_audio(archive, train+validation)
    x, kept = extract(waves[:len(train)])
    y, accepted = extract(waves[len(train):])
    labels = np.array([LABELS.index(row["label"]) for row in train])[kept]
    truth = np.array([LABELS.index(row["label"]) for row in validation])
    require(np.bincount(labels, minlength=10).tolist() == TRAIN_COUNTS and len(accepted) == 287,
            "Changed cohort")
    hits, scores = {}, {}

    def evaluate(name, index, queries):
        predictions = [index.predict(q) for q in queries]
        hits[name], scores[name] = dev.score(truth, accepted, predictions)

    with dev.corpus.compiled_kernel() as library:
        for profile, channels, mode in GRID:
            refs, queries = transform(x[profile], y[profile], channels, mode)
            index = dev.corpus.ExactDTW(library, np.concatenate(refs), list(map(len, refs)), labels)
            evaluate(f"{profile}_{channels}_{mode}", index, queries)
            if (profile, channels, mode) == ("v2", 15, "cmn"):
                evaluate("frozen_67", frozen_index(models, metadata, library), queries)
    check_controls(scores)
    return dict(labels=LABELS, scores=scores, contrasts=contrasts(truth, hits))
