"""8.7: exact digit-count automata composed with the frozen word HMMs."""
from dataclasses import dataclass
from math import isfinite, log

import numpy as np

from experiments import connected_duration_85 as duration
from experiments.connected_digits_83 import SILENCE
from speech_processing.recognition.connected_hmm import Segment, _network, decode


@dataclass(frozen=True)
class DigitGrammar:
    """Partial DFA over the acoustic vocabulary. None denotes the free loop."""
    lengths: tuple[int, ...] | None

    def advance(self, state, label):
        if label == SILENCE or self.lengths is None:
            return state
        return state + 1 if state < max(self.lengths) else None

    def accepts(self, segments):
        state = 0
        for segment in segments:
            state = self.advance(state, segment.label)
            if state is None:
                return False
        return self.final(state)

    def final(self, state):
        return state == 0 or self.lengths is None or state in self.lengths


FORMATS = {
    "free": DigitGrammar(None),
    "wide": DigitGrammar(tuple(range(1, 7))),
    "short": DigitGrammar((2, 3, 4)),
    "pairs": DigitGrammar((2, 4)),
}
COSTS = {"control": (0., 0.), "C": duration.VARIANTS["C"]}


def _trace(grammar, finished, starts, parents, labels, previous, variant):
    finals = [q for q in range(len(finished)) if grammar.final(q)]
    scores = finished[finals, :, variant]
    q, word = divmod(int(scores.argmax()), len(labels))
    best = float(scores[q, word]) + log(duration.EXIT) + log(duration.END)
    if not isfinite(best):
        return None
    state = finals[q]
    stop = len(starts)
    segments = []
    while stop:
        state = previous[state, word]
        start = int(starts[stop-1, state, word, variant])
        segments.append(Segment(labels[word], start, stop))
        word = parents[start, state, word, variant]
        stop = start
    return duration.Result(best, tuple(reversed(segments)))


def bounded(models, observations, profile):
    """Share all prefixes of the three finite formats; apply distinct final masks."""
    x = np.asarray(observations)
    if x.ndim not in (1, 2) or not x.size or SILENCE not in models or len(models) < 2:
        raise ValueError("Expected observations, digits and an emitting silence")
    states, arcs, first, last, emissions = _network(models, x, SILENCE, duration.EXIT, duration.END)
    labels = [states[i][0] for i in first]
    frames, width = emissions.shape
    words = len(labels)
    costs = duration._costs(labels, SILENCE, profile, frames, COSTS)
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

    # For a fixed label each destination has at most one predecessor in this DFA.
    chain = FORMATS["wide"]
    size = max(chain.lengths) + 1
    previous = np.full((size, words), -1, dtype=int)
    for q in range(size):
        for w, label in enumerate(labels):
            target = chain.advance(q, label)
            if target is not None:
                previous[target, w] = q
    dest, word = np.nonzero(previous >= 0)
    source = previous[dest, word]

    # entry[s,q,w,k]: prefix before starting word w at s, having consumed q
    # digits, for cost profile k. Within-word acoustics do not depend on q.
    entry = np.full((frames, size, words, len(COSTS)), -np.inf)
    entry[0, 0] = -log(words)
    starts = np.empty(entry.shape, dtype=np.int32)
    parents = np.full(entry.shape, -1, dtype=np.int32)
    active = np.empty_like(emissions)
    step = np.empty_like(active)
    finished = np.full(entry.shape[1:], -np.inf)
    for t, emission in enumerate(emissions):
        if t:
            np.add(active[:t, :-1], advance[1:], out=step[:t, 1:])
            active[:t] += stay
            np.maximum(active[:t, 1:], step[:t, 1:], out=active[:t, 1:])
            active[:t] += emission
        active[t] = -np.inf
        active[t, first] = emission[first]
        # Keep every start until the complete segment duration is known.
        scores = entry[:t+1] + active[:t+1, None, last, None]
        scores -= costs[t::-1, None]
        starts[t] = scores.argmax(axis=0)
        closed = scores.max(axis=0)
        finished[dest, word] = closed[source, word]
        if t+1 < frames:
            restart = finished[:, :, None, :] + links[None, :, :, None]
            parents[t+1] = restart.argmax(axis=1)
            entry[t+1] = restart.max(axis=1)

    return {name: {key: _trace(grammar, finished, starts, parents, labels, previous, k)
                   for k, key in enumerate(COSTS)}
            for name, grammar in FORMATS.items() if grammar.lengths is not None}


def search(models, observations, profile):
    """An admissible unrestricted optimum remains optimal, including exact ties."""
    free = {"control": decode(models, observations, silence=SILENCE),
            **duration.search(models, observations, profile, silence=SILENCE,
                              variants={"C": COSTS["C"]})}
    product = None
    results = {"free": free}
    for name, grammar in FORMATS.items():
        if name == "free":
            continue
        results[name] = {}
        for key, path in free.items():
            if path is None or grammar.accepts(path.segments):
                results[name][key] = path
                continue
            if product is None:
                product = bounded(models, observations, profile)
            constrained = product[name][key]
            if constrained is not None and (not grammar.accepts(constrained.segments)
                                            or constrained.log_score > path.log_score + 1e-7):
                raise ArithmeticError("Invalid constrained optimum")
            results[name][key] = constrained
    return results
