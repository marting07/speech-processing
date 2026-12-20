"""4.7.6: explain the frozen local decision, never modify the tracker."""
from dataclasses import dataclass

import numpy as np

from .formant_assignment import EPS
from .formant_costs import TERMS, check
from .multiorder import choose

ROLES = ("F1", "F2", "F3")
POSITIONS = np.arange(3)


@dataclass(frozen=True)
class Comparison:
    local: np.ndarray
    alternative: np.ndarray
    dp: np.ndarray
    chosen_terms: np.ndarray
    alternative_terms: np.ndarray
    dp_terms: np.ndarray

    @property
    def delta(self):
        return self.alternative_terms-self.chosen_terms


def compare(frame, terms, dp, target):
    """Find the cheapest feasible F2 alternative after unconstrained inference."""
    if not np.isfinite(target) or terms.shape != (len(frame.hz), 3, len(TERMS)):
        raise ValueError("Invalid target or term grid")
    check(terms.sum(axis=2), frame.consensus)
    if not (frame.triples == dp).all(axis=1).any():
        raise ValueError("DP pick is not an admissible triple")
    chosen = choose(frame, "Consensus")
    near = abs(frame.hz-target) <= 100
    allowed = near[frame.triples[:, 1]]
    if near[chosen[1]] or not allowed.any():
        raise ValueError("Expected a missed but feasible F2")
    triples = frame.triples[allowed]
    scores = frame.consensus[triples, POSITIONS].sum(axis=1)
    alternative = triples[scores.argmin()]
    result = Comparison(chosen, alternative, dp, terms[chosen, POSITIONS],
                        terms[alternative, POSITIONS], terms[dp, POSITIONS])
    gap = scores.min()-frame.consensus[chosen, POSITIONS].sum()
    check(result.delta.sum(), gap)
    if gap < -EPS or (near[dp[1]] and result.dp_terms.sum()+EPS < scores.min()):
        raise ArithmeticError("Local minimum violated")
    return result


def leading(values):
    """Unique largest positive contribution; do not turn ties into winners."""
    peak = max(values)
    if peak <= EPS:
        return "none"
    indices = np.flatnonzero(peak-values <= EPS)
    return TERMS[indices[0]] if len(indices) == 1 else "tie"


def describe(frame, comparison):
    """Keep the raw per-role scores for independent reconstruction."""
    result = dict(gap=float(comparison.delta.sum()),
                  leader=leading(comparison.delta.sum(axis=0)),
                  dp_same_f2=int(comparison.alternative[1] == comparison.dp[1]),
                  dp_same_triple=int(np.array_equal(comparison.alternative, comparison.dp)))
    roles = []
    for k, role in enumerate(ROLES):
        row = dict(role=role, changed=int(comparison.local[k] != comparison.alternative[k]))
        for label, picks, terms in (("local", comparison.local, comparison.chosen_terms),
                                    ("alternative", comparison.alternative, comparison.alternative_terms),
                                    ("dp", comparison.dp, comparison.dp_terms)):
            idx = picks[k]
            row[label+"_index"] = int(idx)
            row[label+"_hz"] = float(frame.hz[idx])
            row[label+"_order"] = int(frame.order[idx])
            row[label+"_cost"] = float(terms[k].sum())
            for term, value in zip(TERMS, terms[k], strict=True):
                row[label+"_"+term] = float(value)
        roles.append(row)
    return result, roles
