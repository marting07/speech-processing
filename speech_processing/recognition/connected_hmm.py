"""Exact offline word-loop Viterbi. No segmentation, training, file or UI access."""
from dataclasses import dataclass
from math import isfinite, log, log1p
from numbers import Real
from typing import Mapping

import numpy as np

from .hmm import _gaussian_diag_logpdf, _log_probabilities


@dataclass(frozen=True)
class Segment:
    """A model occurrence spanning [start, stop) frames."""
    label: str
    start: int
    stop: int


@dataclass(frozen=True)
class Decoding:
    log_score: float
    path: tuple[tuple[str, int], ...]
    segments: tuple[Segment, ...]
    silence: str | None

    @property
    def words(self) -> tuple[str, ...]:
        return tuple(s.label for s in self.segments if s.label != self.silence)


@dataclass(frozen=True)
class _Arc:
    source: int
    weight: float
    restart: bool = False


def _matrix(values, name):
    data = np.asarray(values)
    if (data.ndim != 2 or not data.size or data.dtype.kind not in "iuf"
            or not np.isfinite(data).all()):
        raise ValueError(f"Expected a nonempty finite real matrix: {name}")
    return data.astype(float, copy=False)


def _probabilities(values, name):
    p = _matrix(values, name)
    if np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(axis=1), 1., atol=1e-9, rtol=0):
        raise ValueError(f"Invalid probability rows: {name}")
    return p


def _topology(model):
    a = _probabilities(model.get("a"), "transitions")
    n = len(a)
    pi = np.asarray(model.get("pi"))
    if (a.shape != (n, n) or pi.shape != (n,) or pi.dtype.kind not in "iuf"
            or not 1.-1e-9 <= pi[0] <= 1 or np.any(pi[1:] != 0)
            or np.any(np.tril(a, -1)) or np.any(np.triu(a, 2))):
        raise ValueError("Expected a left-to-right model starting at state zero")
    return a


def _emissions(model, observations, n):
    if "b" in model:
        b = _probabilities(model["b"], "emissions")
        if (len(b) != n or "mu" in model or "var" in model
                or observations.ndim != 1 or observations.dtype.kind not in "iu"
                or np.any(observations < 0) or np.any(observations >= b.shape[1])):
            raise ValueError("Expected one valid discrete symbol per frame")
        return _log_probabilities(b[:, observations].T), b.shape[1]

    mu = _matrix(model.get("mu"), "means")
    var = _matrix(model.get("var"), "variances")
    if len(mu) != n:
        raise ValueError("Each state needs its own Gaussian")
    return _gaussian_diag_logpdf(_matrix(observations, "features"), mu, var), mu.shape[1]


def _network(models, observations, silence, exit_prob, end_prob):
    labels = sorted(models)
    states, incoming, emissions = [], [], []
    first, last = {}, {}
    width = None
    for label in labels:
        model = models[label]
        if not isinstance(model, Mapping):
            raise ValueError("Expected an HMM per label")
        a = _topology(model)
        scores, dimension = _emissions(model, observations, len(a))
        if width is not None and width != dimension:
            raise ValueError("All models must share an observation space")
        width = dimension
        emissions.append(scores)
        start = first[label] = len(states)
        last[label] = start+len(a)-1
        for j in range(len(a)):
            states.append((label, j))
            arcs = []
            if j and a[j-1, j] > 0:
                arcs.append(_Arc(start+j-1, log(a[j-1, j])))
            if j == len(a)-1:
                if exit_prob < 1:
                    arcs.append(_Arc(start+j, log1p(-exit_prob)))
            elif a[j, j] > 0:
                arcs.append(_Arc(start+j, log(a[j, j])))
            incoming.append(arcs)

    # Keep parallel stay/restart arcs distinct even for a one-state word.
    # Internal arcs precede restarts, then lower predecessor wins exact ties.
    for label in labels:
        targets = [w for w in labels if w != silence or label != silence]
        # Log the arc once so identical representable masses remain tied.
        # Fall back to sums when the product underflows.
        mass = exit_prob*(1-end_prob)/len(targets)
        weight = log(mass) if mass else log(exit_prob)+log1p(-end_prob)-log(len(targets))
        for target in targets:
            incoming[first[target]].append(_Arc(last[label], weight, True))
    return states, incoming, list(first.values()), list(last.values()), np.concatenate(emissions, axis=1)


def decode(models: Mapping, observations, *, silence: str | None = None,
           exit_prob: float = .4, end_prob: float = .25) -> Decoding | None:
    """Decode symbol IDs [T] or Gaussian features [T,D]. None means no complete path.

    The input HMMs use the existing pi/a/b or pi/a/mu/var schema. Discrete
    observations must be quantized with the same codebook as all models.
    A declared silence is an emitting model, not a free skip or a word.
    """
    if (not isinstance(models, Mapping) or not models
            or any(not isinstance(k, str) or not k.strip() for k in models)
            or (silence is not None and (not isinstance(silence, str)
                                         or silence not in models or len(models) < 2))):
        raise ValueError("Expected a vocabulary and, if requested, a separate silence model")
    if (any(isinstance(p, bool) or not isinstance(p, Real) for p in (exit_prob, end_prob))
            or not 0 < exit_prob <= 1 or not 0 < end_prob < 1):
        raise ValueError("Expected exit probability in (0,1] and end probability in (0,1)")
    x = np.asarray(observations)
    if x.ndim not in (1, 2) or not x.size:
        raise ValueError("Expected a nonempty observation sequence")
    states, incoming, first, last, emissions = _network(models, x, silence, exit_prob, end_prob)
    scores = np.full(len(states), -np.inf)
    scores[first] = -log(len(first))+emissions[0, first]
    parents = np.full(emissions.shape, -1, dtype=np.int32)
    restart = np.zeros(emissions.shape, dtype=bool)
    for t in range(1, len(x)):
        next_scores = np.full(len(states), -np.inf)
        for j, arcs in enumerate(incoming):
            best = -np.inf
            for arc in arcs:
                candidate = scores[arc.source]+arc.weight
                if candidate > best:
                    best = candidate
                    parents[t, j] = arc.source
                    restart[t, j] = arc.restart
            next_scores[j] = best+emissions[t, j]
        scores = next_scores

    state = max(last, key=scores.__getitem__)
    score = float(scores[state])+log(exit_prob)+log(end_prob)
    if not isfinite(score):
        return None

    path, segments = [], []
    stop = len(x)
    for t in range(len(x)-1, -1, -1):
        path.append(states[state])
        if t == 0 or restart[t, state]:
            segments.append(Segment(states[state][0], t, stop))
            stop = t
        if t:
            state = parents[t, state]
    return Decoding(score, tuple(reversed(path)), tuple(reversed(segments)), silence)
