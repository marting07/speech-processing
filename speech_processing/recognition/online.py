"""Classify an already validated query against compatible dictionary records."""
from collections import defaultdict

from .hmm import recognize_with_hmm_continuous, recognize_with_hmm_discrete
from .templates import find_best_match_label


def compare(records, query, feature_type, backend, params):
    if backend == "dtw":
        return find_best_match_label([entry for entry, _ in records], query, feature_type)
    grouped = defaultdict(list)
    for entry, matrix in records:
        grouped[entry["label"]].append(matrix)
    options = {"n_states": params["hmm_states"], "n_iters": params["hmm_iters"]}
    if backend == "hmm-discrete":
        return recognize_with_hmm_discrete(
            grouped, query, codebook_size=params["codebook_size"], **options
        )
    if backend == "hmm-continuous":
        return recognize_with_hmm_continuous(grouped, query, **options)
    raise ValueError(f"Unknown recognition backend: {backend}")
