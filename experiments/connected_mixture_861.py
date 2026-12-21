"""8.6.1: a single silence state with a frame-wise mixture of two emissions."""
from math import isfinite, log

import numpy as np

from experiments import connected_duration_85 as duration
from experiments.connected_digits_83 import SILENCE
from speech_processing.recognition.connected_hmm import Segment, _emissions, _network


def log_mixture(digital, learned):
    """Log of the arithmetic mean, including zero-mass and underflow cases."""
    a, b = np.asarray(digital, dtype=float), np.asarray(learned, dtype=float)
    if a.shape != b.shape or np.any(np.isnan(a) | np.isnan(b) | np.isposinf(a) | np.isposinf(b)):
        raise ValueError("Expected paired log emissions")
    high = np.maximum(a, b)
    finite = np.isfinite(high)
    result = high.copy()
    result[finite] += np.log1p(np.exp(np.minimum(a, b)[finite]-high[finite]))-log(2.)
    return result


def network(models, background, x):
    """Only the silence column changes. The frozen network owns its score matrix."""
    graph = _network(models, x, SILENCE, duration.EXIT, duration.END)
    states, _, _, _, scores = graph
    silence = models[SILENCE]
    if len(silence["pi"]) != 1 or ("b" in silence) != ("b" in background):
        raise ValueError("Expected two single-state emissions of the same type")
    for key in ("pi", "a"):
        if not np.array_equal(silence[key], background[key]):
            raise ValueError("Silence topology changed")
    learned, width = _emissions(background, x, 1)
    if "b" in silence and width != np.shape(silence["b"])[1]:
        raise ValueError("Incompatible symbol vocabulary")
    column = states.index((SILENCE, 0))
    scores[:, column] = log_mixture(scores[:, column], learned[:, 0])
    return graph


def _control(graph):
    """Frame-level Viterbi with the frozen incoming-arc order for ties."""
    states, incoming, first, last, emissions = graph
    frames, width = emissions.shape
    # Rectangular predecessor lists make parallel stay/restart arcs explicit.
    shape = (width, max(map(len, incoming)))
    source = np.zeros(shape, dtype=int)
    weight = np.full(shape, -np.inf)
    restart = np.zeros(shape, dtype=bool)
    for j, arcs in enumerate(incoming):
        for i, arc in enumerate(arcs):
            source[j, i], weight[j, i], restart[j, i] = arc.source, arc.weight, arc.restart
    best = np.full(width, -np.inf)
    best[first] = emissions[0, first]-log(len(first))
    choices = np.empty((frames, width), dtype=int)
    for t in range(1, frames):
        scores = best[source]+weight
        choices[t] = scores.argmax(axis=1)
        best = scores.max(axis=1)+emissions[t]
    j = last[int(best[last].argmax())]
    total = float(best[j])+log(duration.EXIT)+log(duration.END)
    if not isfinite(total):
        return None
    stop, segments = frames, []
    for t in range(frames-1, 0, -1):
        i = choices[t, j]
        if restart[j, i]:
            segments.append(Segment(states[j][0], t, stop))
            stop = t
        j = source[j, i]
    segments.append(Segment(states[j][0], 0, stop))
    return duration.Result(total, tuple(reversed(segments)))


def _with_duration(graph, profile):
    """8.5 C recurrence on precomputed scores, with its original costs and traceback."""
    states, arcs, first, last, emissions = graph
    frames, width = emissions.shape
    labels = [states[i][0] for i in first]
    words = len(labels)
    costs = duration._costs(labels, SILENCE, profile, frames, {"C": duration.VARIANTS["C"]})[:, :, 0]
    stay = np.full(width, -np.inf)
    advance = np.full(width, -np.inf)
    links = np.full((words, words), -np.inf)
    for j, incoming in enumerate(arcs):
        for arc in incoming:
            if arc.restart:
                links[last.index(arc.source), first.index(j)] = arc.weight
            elif arc.source == j:
                stay[j] = arc.weight
            else:
                advance[j] = arc.weight

    entry = np.empty((frames, words))
    entry[0] = -log(words)
    parents = np.full(entry.shape, -1, dtype=np.int32)
    starts = np.empty_like(parents)
    active = np.full((frames, width), -np.inf)
    for t, emission in enumerate(emissions):
        # Keep each possible opening until its word's duration is known.
        if t:
            moved = active[:t, :-1]+advance[1:]
            active[:t] += stay
            np.maximum(active[:t, 1:], moved, out=active[:t, 1:])
            active[:t] += emission
        active[t, first] = emission[first]
        scores = entry[:t+1]+active[:t+1, last]-costs[t::-1]
        starts[t] = scores.argmax(axis=0)
        closed = scores.max(axis=0)
        if t+1 < frames:
            candidates = closed[:, None]+links
            entry[t+1] = candidates.max(axis=0)
            parents[t+1] = candidates.argmax(axis=0)
    return duration._trace(closed, starts[:, :, None], parents[:, :, None], labels, 0)


def paths(models, background, observations, profile):
    x = np.asarray(observations)
    if x.ndim not in (1, 2) or not x.size or SILENCE not in models or len(models) < 2:
        raise ValueError("Expected a word vocabulary, silence and nonempty observations")
    graph = network(models, background, x)
    return {"control": _control(graph), "C": _with_duration(graph, profile)}
