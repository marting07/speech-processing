"""4.8.8: signed margins for admissible triples, not a selection rule."""
from dataclasses import dataclass

import numpy as np

from .consensus_variants import alternatives, flatness, role_support
from .formant_assignment import EPS
from .formant_consensus import POSITIONS, ROLES, leading
from .formant_costs import TERMS, check
from .formant_tradeoffs import pattern, state
from .multiorder import choose
from .vocal_tract import FS


def grids(frame, terms, spectrum):
    """Recover D's individual terms and check each against its frozen variant."""
    check(terms.sum(axis=2), frame.consensus)
    variants = alternatives(frame, terms, spectrum)
    power = spectrum**2
    bins = np.arange(len(power))*FS/(2*(len(power)-1))
    local = np.array([flatness(power[abs(bins-f) <= 500]) for f in frame.hz])
    d = terms.copy()
    d[:, :, TERMS.index("width")] *= 1-.5*flatness(power[1:-1])
    d[:, :, TERMS.index("contrast")] *= (1-.5*local[:, None])
    d[:, :, TERMS.index("support")] = -.6*role_support(frame)
    for name, term in (("A", "width"), ("B", "support"), ("C", "contrast")):
        k = TERMS.index(term)
        check(d[:, :, k]-terms[:, :, k], variants[name].consensus-frame.consensus)
    check(d.sum(axis=2), variants["D"].consensus)
    return {"4.5": (frame, terms), "D": (variants["D"], d)}


@dataclass(frozen=True)
class Ranking:
    frame: object
    values: np.ndarray  # triple, role, term
    scores: np.ndarray
    local: int


def rank(frame, terms):
    """Always select using the original scores, not re-summed components."""
    if terms.shape != (len(frame.hz), 3, len(TERMS)) or not len(frame.triples):
        raise ValueError("Expected a complete term grid and admissible triples")
    scores = frame.consensus[frame.triples, POSITIONS].sum(axis=1)
    values = terms[frame.triples, POSITIONS]
    check(values.sum(axis=(1, 2)), scores)
    winner = int(scores.argmin())
    if not np.array_equal(choose(frame, "Consensus"), frame.triples[winner]):
        raise ArithmeticError("Local choice mismatch")
    return Ranking(frame, values, scores, winner)


@dataclass(frozen=True)
class Contrast:
    correct: int
    incorrect: int | None
    hit: bool
    count: int
    dp: int
    dp_hit: bool
    final_hit: bool


def contrast(ranking, ref, dp, final):
    if ref.shape != (3,) or not np.isfinite([ref, final]).all():
        raise ValueError("Expected finite reference and final triples")
    frame = ranking.frame
    matches = np.flatnonzero((frame.triples == dp).all(axis=1))
    if len(matches) != 1:
        raise ValueError("DP triple not uniquely identified")
    correct = (abs(frame.hz[frame.triples]-ref) <= 100.).all(axis=1)
    good, bad = np.flatnonzero(correct), np.flatnonzero(~correct)
    if not len(good):
        raise ValueError("No jointly correct triple")
    a = int(good[ranking.scores[good].argmin()])
    b = int(bad[ranking.scores[bad].argmin()]) if len(bad) else None
    hit = bool(correct[ranking.local])
    if ranking.local != (a if hit else b):
        raise ArithmeticError("Minimum mismatch")
    return Contrast(a, b, hit, len(good), int(matches[0]), bool(correct[matches[0]]),
                    bool((abs(final-ref) <= 100.).all()))


def contributions(ranking, correct, incorrect):
    values = ranking.values[correct]-ranking.values[incorrect]
    check(values.sum(), ranking.scores[correct]-ranking.scores[incorrect])
    return values


def term_fields(values):
    return dict(zip(TERMS, map(float, values), strict=True))


def describe(ranking, comparison, ref):
    c, frame, scores = comparison, ranking.frame, ranking.scores
    local = ranking.local
    picks = dict(local=local, correct=c.correct, incorrect=c.incorrect, dp=c.dp)
    near = abs(scores-scores[c.correct]) <= EPS
    outside = pattern(abs(frame.hz[frame.triples[local]]-ref) > 100)
    delta = None if c.incorrect is None else contributions(ranking, c.correct, c.incorrect)
    row = dict(triples=len(scores), viable=c.count, local_hit=int(c.hit),
               dp_hit=int(c.dp_hit), final_hit=int(c.final_hit), outside=outside,
               correct_rank=1+int((scores < scores[c.correct]-EPS).sum()),
               at_correct_cost=int(near.sum()),
               dp_same_correct=int(c.dp == c.correct),
               local_gap=float(scores[c.correct]-scores[local]))
    for name, pos in picks.items():
        row[name+"_index"] = pos if pos is not None else ""
        row[name+"_cost"] = float(scores[pos]) if pos is not None else ""
    roles = []
    for k, role in enumerate(ROLES):
        item = dict(role=role, ref=float(ref[k]))
        for name, pos in picks.items():
            idx = frame.triples[pos, k] if pos is not None else None
            for key, array in (("hz", frame.hz), ("bw", frame.bw), ("order", frame.order)):
                item[name+"_"+key] = array[idx] if idx is not None else ""
            item[name+"_pole"] = idx if idx is not None else ""
            for j, term in enumerate(TERMS):
                item[name+"_"+term] = float(ranking.values[pos, k, j]) if idx is not None else ""
        roles.append(item)
    for item, vector in zip([row, *roles], [None]*4 if delta is None else
                            [delta.sum(axis=0), *delta], strict=True):
        item["gap"] = "" if vector is None else float(vector.sum())
        item["leader"] = "unopposed" if vector is None else leading(-vector if c.hit else vector)
        item.update({k: "" for k in TERMS} if vector is None else term_fields(vector))
    return row, roles


def paired(base, d, a, b):
    """Decompose D minus 4.5 using 4.5's correct/incorrect pair as fixed anchors."""
    if not (np.array_equal(base.frame.triples, d.frame.triples)
            and np.array_equal(base.frame.hz, d.frame.hz) and a.count == b.count):
        raise ValueError("Different candidate sets")
    row = dict(event=state(a.hit, b.hit), same_local=int(base.local == d.local),
               same_correct=int(a.correct == b.correct), same_incorrect=int(a.incorrect == b.incorrect))
    if a.incorrect is None or b.incorrect is None:
        return dict(row, **{k: "" for k in (*TERMS, "fixed", "correct_switch", "incorrect_switch", "total")})
    first = contributions(base, a.correct, a.incorrect)
    fixed = contributions(d, a.correct, a.incorrect)
    last = contributions(d, b.correct, b.incorrect)
    difference = (fixed-first).sum(axis=0)
    correct = d.scores[b.correct]-d.scores[a.correct]
    incorrect = d.scores[a.incorrect]-d.scores[b.incorrect]
    if correct > EPS or incorrect < -EPS:
        raise ArithmeticError("Invalid replacement costs")
    change = last.sum()-first.sum()
    check(difference.sum()+correct+incorrect, change)
    return dict(row, **term_fields(difference), fixed=float(difference.sum()),
                correct_switch=float(correct), incorrect_switch=float(incorrect), total=float(change))
