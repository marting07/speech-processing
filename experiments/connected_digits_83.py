"""Development-only CV7 mosaics. Models and samples stay in memory."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from experiments import frozen_digits_67 as corpus
from experiments.frozen_digits_67 import LABELS, require
from speech_processing.recognition import hmm
from speech_processing.recognition.connected_hmm import Segment

SILENCE = "sil"
TRAIN_PER_DIGIT = 48
K = 64


def selection(path, manifest):
    validation = corpus.development(path, manifest)
    # 6.7 exposes validation only. Recheck the same prefix before using train.
    with path.open("rb") as stream:
        prefix = bytearray()
        for line in stream:
            if line == b'    "validation": [\n':
                break
            prefix.extend(line)
            require(len(prefix) < 1_200_000, "Unexpected training prefix")
    require(sha256(prefix).hexdigest() == manifest["training_manifest_sha256"],
            "Training selection changed")
    rows = json.loads(prefix.rstrip()[:-1]+b"}}")["subsets"]["train"]
    corpus.validate_folds({"train": rows, "validation": validation})
    train = []
    for word in LABELS:
        train.extend([row for row in rows if row["label"] == word][:TRAIN_PER_DIGIT])
    return train, validation


def groups(rows):
    speakers = defaultdict(list)
    digits = defaultdict(list)
    for i, row in enumerate(rows):
        speakers[row["speaker"]].append(i)
        digits[row["label"]].append(i)
    same = [group for group in speakers.values() if len(group) >= 2]
    require(same and set(digits) == set(LABELS) and all(len(g) % 2 == 0 for g in digits.values()),
            "Incomplete panel")
    pairs = []
    for word in LABELS:
        ids = digits[word]
        pairs.extend([i, j] for i, j in zip(ids[::2], ids[1::2]))
    require(all(rows[i]["speaker"] != rows[j]["speaker"] for i, j in pairs),
            "Repeated speaker within a pair")
    return {"same_speaker": same, "repeat_cross_speaker": pairs}


def join(tokens, gap_ms):
    """Build a waveform and map sample limits to MFCC centers for scoring only."""
    parts, intervals = [], []
    offset = 0
    for word, samples in tokens:
        if parts:
            gap = np.zeros(8*gap_ms)
            parts.append(gap)
            offset += len(gap)
        intervals.append((word, offset, offset+len(samples)))
        parts.append(samples)
        offset += len(samples)
    centers = np.arange(120, offset-120+1, 80)
    refs = [Segment(w, int(centers.searchsorted(a)), int(centers.searchsorted(b)))
            for w, a, b in intervals]
    require(all(r.start < r.stop for r in refs), "Token with no frame center")
    return np.concatenate(parts), refs


@dataclass
class Acoustics:
    mean: np.ndarray
    scale: np.ndarray
    codebook: np.ndarray
    models: dict

    def symbols(self, x):
        ids = hmm._quantize_sequence(x, self.codebook)
        zero = self.models["continuous"][SILENCE]["mu"][0]
        ids[np.all(x == zero, axis=1)] = K
        return ids

    def observations(self, samples):
        x = (corpus.features(samples)-self.mean)/self.scale
        return {"discrete": self.symbols(x), "continuous": x}


def fit(training):
    """Fit both acoustic families from the same training frames, never validation."""
    by_word = {word: [] for word in LABELS}
    for label, samples in training:
        by_word[label].append(corpus.features(samples).astype(float))
    require(all(by_word.values()), "Missing training digit")
    frames = np.concatenate([x for seqs in by_word.values() for x in seqs])
    mean = frames.mean(axis=0)
    scale = np.maximum(frames.std(axis=0), 1e-6)
    require(len(frames[::4]) >= K, "Insufficient codebook training frames")
    book = hmm._kmeans_codebook((frames[::4]-mean)/scale, K, seed=13)
    zero = (corpus.features(np.zeros(800))[0]-mean)/scale
    single = dict(pi=np.ones(1), a=np.ones((1, 1)))
    continuous = {SILENCE: dict(**single, mu=zero[None, :], var=np.full((1, len(mean)), .01))}
    discrete = {SILENCE: dict(**single, b=np.eye(1, K+1, K))}
    fitted = Acoustics(mean, scale, book, {"discrete": discrete, "continuous": continuous})
    for word, seqs in by_word.items():
        x = [(s-mean)/scale for s in seqs]
        continuous[word] = hmm._train_continuous_hmm(x, 5, 6)
        symbols = [fitted.symbols(s) for s in x]
        discrete[word] = hmm._train_discrete_hmm(symbols, 5, K+1, 6)
    return fitted
