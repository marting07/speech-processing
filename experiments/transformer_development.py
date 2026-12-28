"""T.6: pinned CV7 development selection and paired in-memory training."""
from hashlib import sha256
import json

import numpy as np

from experiments import frozen_digits_67 as corpus
from experiments.frozen_digits_67 import LABELS, require
from experiments.transformer_adam import Adam
from experiments.transformer_encoder import WordEncoder
from scripts.benchmark_transformer_t2 import features


def selection(path, metadata):
    validation = corpus.development(path, metadata)
    # The frozen reader validates both roles but returns only validation.
    prefix = bytearray()
    with path.open("rb") as stream:
        for line in stream:
            if line == b'    "validation": [\n':
                break
            prefix.extend(line)
            require(len(prefix) < 1_200_000, "Unexpected training prefix")
    require(sha256(prefix).hexdigest() == metadata["training_manifest_sha256"],
            "Training provenance changed")
    train = json.loads(prefix.rstrip()[:-1]+b"}}")["subsets"]["train"]
    corpus.validate_folds({"train": train, "validation": validation})
    return train, validation


def extract(waves):
    pairs, indices = [], []
    for index, wave in enumerate(waves):
        cut, _ = corpus.profile.energy_cut(wave)
        if cut is not None:
            indices.append(index)
            pairs.append(features(cut))
    return pairs, np.array(indices, dtype=int)


def normalize(train, validation):
    frames = np.concatenate(train)
    mean, std = frames.mean(axis=0), frames.std(axis=0)
    scale = np.where(np.ptp(frames, axis=0) == 0, 1., std)
    return tuple([(item-mean)/scale for item in role] for role in (train, validation))


def batches(size, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    order = np.concatenate([rng.permutation(size) for _ in range((6400+size-1)//size)])
    return order[:6400].reshape(400, 16)


def pack(items):
    lengths = np.array([len(x) for x in items])
    valid = np.arange(max(lengths)) < lengths[:, None]
    x = np.zeros((*valid.shape, items[0].shape[1]))
    x[valid] = np.concatenate(items)
    return x, valid


def predict(model, items):
    guesses = np.empty(len(items), dtype=int)
    for i in range(0, len(items), 16):
        logits, _ = model.forward(*pack(items[i:i+16]))
        guesses[i:i+16] = logits.argmax(axis=1)
    return guesses


def fit(train, labels, validation, seed, order):
    model = WordEncoder(train[0].shape[1], 10, seed=seed)
    optimizer = Adam(model.params)
    losses = []
    for batch in order:
        x, mask = pack([train[i] for i in batch])
        loss, gradients, _ = model.loss_and_gradients(x, mask, labels[batch])
        optimizer.step(gradients)
        losses.append(loss)
    require(optimizer.steps == 400, "Wrong training budget")
    return predict(model, validation), dict(
        parameters=sum(w.size for w in model.params.values()),
        loss_first=float(np.mean(losses[:40])), loss_last=float(np.mean(losses[-40:])),
        train_top1=float(np.mean(predict(model, train) == labels)))


def score(truth, accepted, predictions):
    full = np.full(len(truth), 10)
    full[accepted] = predictions
    matrix = np.zeros((10, 11), dtype=int)
    np.add.at(matrix, (truth, full), 1)
    hits = matrix.diagonal()
    support = matrix.sum(axis=1)
    require(np.all(support > 0), "Missing validation class")
    f1 = 2*hits/(support+matrix[:, :10].sum(axis=0))
    return full == truth, dict(top1=float(hits.sum()/len(truth)),
                               macro_f1=float(f1.mean()), confusion=matrix.tolist())


def compare(train, labels, validation, accepted, truth):
    counts = np.bincount(labels, minlength=10)
    require(len(counts) == 10 and np.all(counts > 0), "Missing training class")
    views = {}
    for i, name in enumerate(("log_mel", "mfcc")):
        views[name] = normalize([p[i] for p in train], [p[i] for p in validation])
    trials = []
    for seed in (17, 29, 47):
        order = batches(len(train), seed)
        trial, correct = dict(seed=seed), {}
        for name, (x, y) in views.items():
            guesses, training = fit(x, labels, y, seed, order)
            correct[name], metrics = score(truth, accepted, guesses)
            trial[name] = {**training, **metrics}
        a, b = correct["log_mel"], correct["mfcc"]
        trial["paired"] = dict(both=int(sum(a & b)), mel_only=int(sum(a & ~b)),
                               mfcc_only=int(sum(~a & b)), neither=int(sum(~a & ~b)))
        trials.append(trial)
    return dict(labels=LABELS, train_accepted=counts.tolist(), validation_accepted=len(accepted),
                trials=trials)


def run(models, plan, archive):
    train, validation = selection(plan, corpus.metadata(models))
    waves = corpus.validation_audio(archive, train+validation)
    x, kept = extract(waves[:len(train)])
    y, accepted = extract(waves[len(train):])
    labels = np.array([LABELS.index(row["label"]) for row in train])
    truth = np.array([LABELS.index(row["label"]) for row in validation])
    return compare(x, labels[kept], y, accepted, truth)
