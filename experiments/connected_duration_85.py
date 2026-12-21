"""Exact word-duration Viterbi for the fixed 8.1 network, outside the desktop."""
from dataclasses import dataclass
from math import isfinite, log, sqrt

import numpy as np

from speech_processing.recognition.connected_hmm import Segment, _network

EXIT, END = .4, .25
OPENING = log(1000.)
VARIANTS = {"A": (OPENING, 0.), "B": (0., 1.), "C": (OPENING, 1.)}


@dataclass(frozen=True)
class Result:
    log_score: float
    segments: tuple[Segment, ...]


def fit_lengths(lengths):
    """Population moments in log frames. Input is grouped training lengths only."""
    fitted = {}
    for word, counts in lengths.items():
        if not counts or any(not isinstance(d, int) or isinstance(d, bool) or d < 1 for d in counts):
            raise ValueError("Expected positive training frame counts")
        values = [log(d) for d in counts]
        mean = sum(values)/len(values)
        sigma = sqrt(sum((v-mean)**2 for v in values)/len(values))
        fitted[word] = (mean, max(.15, sigma))
    return fitted


def _costs(labels, silence, lengths, frames, variants):
    if set(lengths) != set(labels)-{silence}:
        raise ValueError("Duration profiles must cover exactly the words")
    weights = np.asarray(list(variants.values()), dtype=float)
    if weights.shape != (len(variants), 2) or not len(weights) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Expected finite nonnegative weights")
    cost = np.zeros((frames, len(labels), len(weights)))
    log_d = np.log(np.arange(1, frames+1, dtype=float))
    for j, label in enumerate(labels):
        if label != silence:
            mean, sigma = lengths[label]
            if not isfinite(mean) or not isfinite(sigma) or sigma <= 0:
                raise ValueError("Invalid duration profile")
            deviation = .5*((log_d-mean)/sigma)**2
            cost[:, j] = weights[:, 0]+deviation[:, None]*weights[:, 1]
    return cost


def _trace(score, starts, parents, labels, variant):
    word = int(score.argmax())
    best = float(score[word])+log(EXIT)+log(END)
    if not isfinite(best):
        return None
    stop = len(starts)
    segments = []
    while stop:
        start = int(starts[stop-1, word, variant])
        segments.append(Segment(labels[word], start, stop))
        word = int(parents[start, word, variant])
        stop = start
    return Result(best, tuple(reversed(segments)))


def search(models, observations, lengths, *, silence, variants=VARIANTS):
    """Return optimal segments per cost pair. No word-count limit or duration pruning."""
    x = np.asarray(observations)
    if x.ndim not in (1, 2) or not x.size or not models or (silence is not None and
                                                         (silence not in models or len(models) < 2)):
        raise ValueError("Invalid observations or vocabulary")
    states, arcs, first, last, emissions = _network(models, x, silence, EXIT, END)
    labels = [states[i][0] for i in first]
    t_size, width = emissions.shape
    words, count = len(labels), len(variants)
    cost = _costs(labels, silence, lengths, t_size, variants)
    stay = np.full(width, -np.inf)
    advance = np.full(width, -np.inf)
    restart = np.full((words, words), -np.inf)
    for j, incoming in enumerate(arcs):
        for arc in incoming:
            if arc.restart:
                restart[last.index(arc.source), first.index(j)] = arc.weight
            elif arc.source == j:
                stay[j] = arc.weight
            else:
                advance[j] = arc.weight

    # Each row keeps the best within-word path for one possible start.
    # Do not merge starts before the duration cost is known.
    active = np.empty((t_size, width))
    step = np.empty_like(active)
    entry = np.empty((t_size, words, count))
    entry[0] = -log(words)
    starts = np.empty(entry.shape, dtype=np.int32)
    parents = np.full(entry.shape, -1, dtype=np.int32)
    for t, emission in enumerate(emissions):
        if t:
            np.add(active[:t, :-1], advance[1:], out=step[:t, 1:])
            active[:t] += stay
            np.maximum(active[:t, 1:], step[:t, 1:], out=active[:t, 1:])
            active[:t] += emission
        active[t] = -np.inf
        active[t, first] = emission[first]
        # For start s, d=t-s+1 and costs are indexed from d=1.
        scores = entry[:t+1]+active[:t+1, last, None]-cost[t::-1]
        starts[t] = scores.argmax(axis=0)
        finished = scores.max(axis=0)
        if t+1 < t_size:
            next_entry = finished[:, None, :]+restart[:, :, None]
            parents[t+1] = next_entry.argmax(axis=0)
            entry[t+1] = next_entry.max(axis=0)
    return {name: _trace(finished[:, i], starts, parents, labels, i)
            for i, name in enumerate(variants)}
