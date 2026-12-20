"""Persisted HMM training/inference helpers for isolated-word recognition."""

from __future__ import annotations

import gzip
import os
import pickle
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from speech_processing.recognition.extraction import collect_feature_records, extraction_feature_dim, validate_extraction_config
from speech_processing.recognition.hmm import (
    _prepare_discrete_training,
    _quantize_sequence,
    _score_continuous,
    _score_discrete,
    _train_continuous_hmm,
    _train_discrete_hmm,
)


def train_persisted_hmm_models(
    dictionary: List[Dict[str, Any]],
    feature_type: str,
    model_type: str = "discrete",
    n_states: int = 5,
    codebook_size: int = 32,
    n_iters: int = 10,
) -> Dict[str, Any]:
    """Train per-label HMM models and return serializable bundle."""
    records, config, assumptions = collect_feature_records(dictionary, feature_type)
    grouped = {}
    for entry, matrix in records:
        grouped.setdefault(entry["label"], []).append(matrix)
    if not grouped:
        return {"models": {}, "feature_type": feature_type, "model_type": model_type}

    bundle: Dict[str, Any] = {
        "version": 1,
        "feature_type": feature_type,
        "model_type": model_type,
        "n_states": int(n_states),
        "n_iters": int(n_iters),
        "models": {},
        "extraction_config": config,
        "extraction_assumptions": assumptions,
    }

    if model_type == "discrete":
        eligible, codebook = _prepare_discrete_training(grouped, int(codebook_size))
        if codebook is None:
            return bundle
        n_symbols = codebook.shape[0]
        bundle["codebook"] = codebook
        bundle["codebook_size"] = int(codebook_size)

        for label, seqs in eligible.items():
            obs_seqs = [_quantize_sequence(s, codebook) for s in seqs]
            s_states = min(max(2, n_states), max(2, min(len(s) for s in obs_seqs) - 1))
            model = _train_discrete_hmm(obs_seqs, n_states=s_states, n_symbols=n_symbols, n_iters=n_iters)
            bundle["models"][label] = model
    else:
        for label, seqs in grouped.items():
            valid = [s for s in seqs if s.shape[0] >= 2]
            if not valid:
                continue
            s_states = min(max(2, n_states), max(2, min(s.shape[0] for s in valid) - 1))
            model = _train_continuous_hmm(valid, n_states=s_states, n_iters=n_iters)
            bundle["models"][label] = model

    return bundle


def hmm_bundle_feature_dim(bundle: Dict[str, Any]) -> Optional[int]:
    """Infer legacy feature width without pretending its extraction settings are known."""
    if bundle.get("extraction_config") is not None:
        config = validate_extraction_config(bundle["extraction_config"], bundle.get("feature_type", "mfcc"))
        return extraction_feature_dim(config)
    if bundle.get("model_type", "discrete") == "discrete":
        codebook = np.asarray(bundle.get("codebook", []))
        return codebook.shape[1] if codebook.ndim == 2 else None
    models = bundle.get("models", {})
    if models:
        means = np.asarray(next(iter(models.values())).get("mu", []))
        return means.shape[1] if means.ndim == 2 else None
    return None


def query_persisted_hmm(bundle: Dict[str, Any], query_features: np.ndarray) -> Tuple[Optional[str], Optional[float], List[Tuple[str, float]]]:
    """Score query against pre-trained models and return ranking."""
    if not bundle or query_features.size == 0:
        return None, None, []

    model_type = bundle.get("model_type", "discrete")
    models: Dict[str, Any] = bundle.get("models", {})
    if not models:
        return None, None, []
    expected_dim = hmm_bundle_feature_dim(bundle)
    if query_features.ndim != 2 or (expected_dim is not None and query_features.shape[1] != expected_dim):
        raise ValueError("Query feature dimensions do not match the persisted HMM")
    if not np.all(np.isfinite(query_features)):
        raise ValueError("Query features must be finite")

    ranking: List[Tuple[str, float]] = []
    if model_type == "discrete":
        codebook = np.array(bundle.get("codebook", []), dtype=float)
        if codebook.size == 0:
            return None, None, []
        q_obs = _quantize_sequence(query_features, codebook)
        for label, model in models.items():
            score = _score_discrete(q_obs, model)
            if np.isfinite(score):
                ranking.append((label, float(score)))
    else:
        for label, model in models.items():
            score = _score_continuous(query_features, model)
            if np.isfinite(score):
                ranking.append((label, float(score)))

    if not ranking:
        return None, None, []
    ranking.sort(key=lambda x: x[1], reverse=True)
    return ranking[0][0], ranking[0][1], ranking


def save_hmm_bundle(bundle: Dict[str, Any], path: str) -> None:
    """Replace the saved bundle only after compression and writing succeed."""
    target = os.path.abspath(path)
    directory = os.path.dirname(target)
    os.makedirs(directory, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=directory, prefix=".hmm-", suffix=".tmp", delete=False,
        ) as raw:
            temporary = raw.name
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=5) as compressed:
                pickle.dump(bundle, compressed, protocol=pickle.HIGHEST_PROTOCOL)
            # Closing the GZip stream writes its trailer before flushing the file.
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def load_hmm_bundle(path: str) -> Dict[str, Any]:
    """Load trained HMM bundle."""
    with gzip.open(path, "rb") as f:
        bundle = pickle.load(f)
    if bundle.get("extraction_config") is not None:
        config = validate_extraction_config(bundle["extraction_config"], bundle.get("feature_type", "mfcc"))
        legacy = dict(bundle, extraction_config=None)
        width = hmm_bundle_feature_dim(legacy)
        if width is not None:
            validate_extraction_config(config, bundle.get("feature_type", "mfcc"), width)
        bundle["extraction_config"] = config
    assumptions = bundle.get("extraction_assumptions", ())
    if not isinstance(assumptions, (list, tuple)) or any(not isinstance(key, str) for key in assumptions):
        raise ValueError("Invalid HMM legacy extraction assumptions")
    return bundle
