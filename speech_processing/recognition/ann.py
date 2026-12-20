"""From-scratch ANN utilities for isolated-word classification."""

from __future__ import annotations

import gzip
import hashlib
import json
import pickle
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from speech_processing.recognition.extraction import collect_feature_records, validate_extraction_config


FEATURE_TYPES = ("mfcc", "bark", "lpc", "wavelet")


def feature_matrix_to_vector(matrix: np.ndarray) -> np.ndarray:
    """Convert variable-length feature sequence to fixed-size vector."""
    if matrix.ndim != 2 or matrix.size == 0:
        return np.zeros(2, dtype=float)
    mean = np.mean(matrix, axis=0)
    std = np.std(matrix, axis=0)
    return np.concatenate([mean, std]).astype(float)


@dataclass
class AnnDataset:
    X: np.ndarray
    y: np.ndarray
    idx_to_label: Dict[int, str]
    sample_ids: Tuple[str, ...]
    extraction_config: Optional[Dict] = None
    extraction_assumptions: Tuple[str, ...] = ()
    speaker_ids: Tuple[Optional[str], ...] = ()


def prepare_ann_dataset(
    dictionary: List[Dict], feature_type: str, idx_to_label: Optional[Dict[int, str]] = None,
) -> AnnDataset:
    """Pool features and fingerprint full matrices, optionally using a saved vocabulary."""
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"Unsupported feature type: {feature_type}")

    vectors: List[np.ndarray] = []
    labels: List[str] = []
    sample_ids: List[str] = []
    speaker_ids: List[Optional[str]] = []
    labels_by_fingerprint = defaultdict(set)
    records, config, assumptions = collect_feature_records(dictionary, feature_type)
    for entry, mat in records:
        label = entry.get("label")
        if not label:
            continue
        if not isinstance(label, str):
            raise ValueError("ANN dictionary labels must be strings")
        vectors.append(feature_matrix_to_vector(mat))
        labels.append(label)
        # Canonical bytes ignore JSON formatting and dictionary ordering, not feature-frame order.
        canonical = np.array(mat, dtype="<f8", order="C", copy=True)
        canonical[canonical == 0] = 0.0
        header = json.dumps([feature_type, label, list(mat.shape)], ensure_ascii=True).encode("ascii")
        sample_ids.append(hashlib.sha256(header + b"\0" + canonical.tobytes()).hexdigest())
        raw_speaker = entry.get("speaker_id")
        if raw_speaker is not None and (not isinstance(raw_speaker, str) or not raw_speaker.strip()):
            raise ValueError("Speaker IDs must be nonempty strings when supplied")
        speaker_ids.append(raw_speaker.strip() if raw_speaker is not None else None)
        fingerprint = hashlib.sha256(repr(mat.shape).encode("ascii") + b"\0" + canonical.tobytes()).hexdigest()
        labels_by_fingerprint[fingerprint].add(label)

    # Validate the labeling independently of which split protocol is available.
    if any(len(labels) > 1 for labels in labels_by_fingerprint.values()):
        raise ValueError("The same feature sequence has conflicting labels")
    if idx_to_label is None:
        idx_to_label = dict(enumerate(sorted(set(labels))))
    else:
        idx_to_label = dict(idx_to_label)
        if set(idx_to_label) != set(range(len(idx_to_label))) or len(set(idx_to_label.values())) != len(idx_to_label):
            raise ValueError("Saved ANN vocabulary must have unique labels and contiguous class IDs")
    label_to_idx = {label: i for i, label in idx_to_label.items()}
    if set(labels) - set(label_to_idx):
        raise ValueError("Dictionary contains labels outside the saved ANN vocabulary; retrain the model")
    if not vectors:
        return AnnDataset(np.empty((0, 0)), np.array([], dtype=int), idx_to_label, (), config, assumptions)
    if len({vector.size for vector in vectors}) != 1:
        raise ValueError("ANN dictionary features have inconsistent dimensions")
    y = np.array([label_to_idx[lab] for lab in labels], dtype=int)
    X = np.stack(vectors).astype(float)
    return AnnDataset(X, y, idx_to_label, tuple(sample_ids), config, assumptions, tuple(speaker_ids))


def dataset_from_dictionary(dictionary: List[Dict], feature_type: str) -> Tuple[np.ndarray, np.ndarray, Dict[int, str]]:
    """Build (X, y, idx_to_label) using entries of one feature type."""
    dataset = prepare_ann_dataset(dictionary, feature_type)
    return dataset.X, dataset.y, dataset.idx_to_label


def train_test_split_indices(n: int, test_ratio: float = 0.2, seed: int = 13) -> Tuple[np.ndarray, np.ndarray]:
    """Legacy unstratified split; ANN workflows use the class-aware splitter."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = max(1, int(round(n * test_ratio))) if n >= 2 else 0
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    if train_idx.size == 0:
        train_idx = test_idx
    return train_idx, test_idx


def _validate_class_ids(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 1 or (y.size and not np.issubdtype(y.dtype, np.integer)) or np.any(y < 0):
        raise ValueError("Class IDs must be a one-dimensional array of nonnegative integers")
    return y


def stratified_train_test_split_indices(
    y: np.ndarray, test_ratio: float = 0.2, seed: int = 13,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split each class by hand, retaining singletons and at least one training sample."""
    y = _validate_class_ids(y)
    if not np.isfinite(test_ratio) or not 0.0 < test_ratio < 1.0:
        raise ValueError("Test ratio must be finite and strictly between 0 and 1")
    rng = np.random.default_rng(seed)
    train, test = [], []
    for class_id in np.unique(y):
        indices = np.flatnonzero(y == class_id)
        rng.shuffle(indices)
        count = indices.size
        n_test = min(count - 1, max(1, int(round(count * test_ratio)))) if count > 1 else 0
        test.extend(indices[:n_test])
        train.extend(indices[n_test:])
    train_idx = np.asarray(train, dtype=int)
    test_idx = np.asarray(test, dtype=int)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


@dataclass(frozen=True)
class AnnEvaluationSplit:
    """Content-addressed experiment membership, including duplicate multiplicity."""

    train_ids: Tuple[str, ...]
    test_ids: Tuple[str, ...]
    test_ratio: float
    seed: int
    version: int = 1
    speaker_signature: Optional[str] = None

    def __post_init__(self):
        if self.version not in (1, 2) or not np.isfinite(self.test_ratio) or not 0 < self.test_ratio < 1:
            raise ValueError("Invalid or unsupported ANN evaluation split metadata")
        if not self.train_ids or any(not isinstance(key, str) or len(key) != 64
                                     or any(c not in "0123456789abcdef" for c in key)
                                     for key in self.train_ids + self.test_ids):
            raise ValueError("ANN evaluation split must contain valid sample fingerprints")
        if self.version == 2:
            if (not isinstance(self.speaker_signature, str) or len(self.speaker_signature) != 64
                    or any(c not in "0123456789abcdef" for c in self.speaker_signature)):
                raise ValueError("Speaker-disjoint split lacks valid speaker metadata")
        elif self.speaker_signature is not None:
            raise ValueError("Recording split cannot declare speaker independence")
        if set(self.train_ids) & set(self.test_ids):
            raise ValueError("ANN evaluation split overlaps training and test records")


def _speaker_signature(dataset: AnnDataset) -> str:
    if (len(dataset.speaker_ids) != len(dataset.sample_ids)
            or not dataset.speaker_ids or not all(dataset.speaker_ids)):
        raise ValueError("Speaker-disjoint evaluation requires every recording to have a known speaker ID")
    by_sample = {}
    for clip_id, speaker in zip(dataset.sample_ids, dataset.speaker_ids):
        if by_sample.setdefault(clip_id, speaker) != speaker:
            raise ValueError("An identical record is attributed to multiple speakers")
    encoded = json.dumps(sorted(zip(dataset.sample_ids, dataset.speaker_ids)), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _speaker_split_indices(dataset: AnnDataset, ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    groups = defaultdict(list)
    for i, speaker in enumerate(dataset.speaker_ids):
        groups[speaker].append(i)
    ordered = sorted(groups)
    rng = np.random.default_rng(seed)
    counts = Counter(dataset.y.tolist())
    target = max(1, round(len(dataset.y) * ratio))
    test = []
    covered = set()
    label_group_counts = Counter(label for rows in groups.values() for label in set(dataset.y[rows].tolist()))
    possible = {label for label, n in label_group_counts.items() if n >= 2}
    for pos in rng.permutation(len(ordered)):
        rows = groups[ordered[pos]]
        group_counts = Counter(dataset.y[rows].tolist())
        # Never remove a label completely from training.
        if any(counts[label] <= n for label, n in group_counts.items()):
            continue
        if not (set(group_counts) - covered) and len(test) >= target:
            continue
        counts.subtract(group_counts)
        covered.update(group_counts)
        test.extend(rows)
        if len(test) >= target and possible <= covered:
            break
    test_set = set(test)
    return (np.array([row for row in range(len(dataset.y)) if row not in test_set], dtype=int),
            np.array(test, dtype=int))


def create_ann_evaluation_split(
    dataset: AnnDataset, test_ratio: float = 0.2, seed: int = 13,
) -> Tuple[AnnEvaluationSplit, np.ndarray, np.ndarray]:
    """Separate known speakers, otherwise retain the explicitly recording-only split."""
    if not np.isfinite(test_ratio) or not 0.0 < test_ratio < 1.0:
        raise ValueError("Test ratio must be finite and strictly between 0 and 1")
    if dataset.speaker_ids and all(dataset.speaker_ids):
        signature = _speaker_signature(dataset)
        train, test = _speaker_split_indices(dataset, test_ratio, seed)
        return AnnEvaluationSplit(
            tuple(dataset.sample_ids[i] for i in train),
            tuple(dataset.sample_ids[i] for i in test), float(test_ratio), int(seed),
            version=2, speaker_signature=signature,
        ), train, test
    groups = defaultdict(list)
    for i, sample_id in enumerate(dataset.sample_ids):
        groups[sample_id].append(i)
    keys = list(groups)
    group_y = np.array([dataset.y[groups[key][0]] for key in keys], dtype=int)
    train_groups, test_groups = stratified_train_test_split_indices(group_y, test_ratio, seed)
    train = np.array([i for g in train_groups for i in groups[keys[g]]], dtype=int)
    test = np.array([i for g in test_groups for i in groups[keys[g]]], dtype=int)
    split = AnnEvaluationSplit(
        train_ids=tuple(dataset.sample_ids[i] for i in train),
        test_ids=tuple(dataset.sample_ids[i] for i in test),
        test_ratio=float(test_ratio), seed=int(seed),
    )
    return split, train, test


def resolve_ann_test_set(model: AnnModel, dictionary: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Recover only saved held-out records; never draw a replacement split."""
    split = model.evaluation_split
    if split is None:
        raise ValueError("This ANN has no saved evaluation split. Retrain and save it before testing.")
    dataset = prepare_ann_dataset(dictionary, model.feature_type, model.idx_to_label)
    if model.extraction_config is not None and dataset.extraction_config != model.extraction_config:
        raise ValueError("Dictionary extraction settings differ from the saved ANN model; restore the experiment or retrain")
    if split.version == 2:
        if _speaker_signature(dataset) != split.speaker_signature:
            raise ValueError("Speaker metadata differs from saved evaluation")
        speaker_by_clip = dict(zip(dataset.sample_ids, dataset.speaker_ids))
        if ({speaker_by_clip.get(clip) for clip in split.train_ids}
                & {speaker_by_clip.get(clip) for clip in split.test_ids}):
            raise ValueError("Saved evaluation overlaps speakers")
    if Counter(dataset.sample_ids) != Counter(split.train_ids + split.test_ids):
        raise ValueError("ANN experiment records changed or are missing. Restore the original dictionary or retrain.")
    if dataset.X.shape[1] != model.input_dim:
        raise ValueError("Dictionary feature dimensions do not match the saved ANN model")
    positions = defaultdict(deque)
    for i, sample_id in enumerate(dataset.sample_ids):
        positions[sample_id].append(i)
    test_indices = np.array([positions[key].popleft() for key in split.test_ids], dtype=int)
    return dataset.X[test_indices], dataset.y[test_indices]


def _one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    m = y.shape[0]
    out = np.zeros((m, n_classes), dtype=float)
    out[np.arange(m), y] = 1.0
    return out


def _softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / (np.sum(exp_z, axis=1, keepdims=True) + 1e-12)


@dataclass
class AnnModel:
    """Simple MLP model container."""

    feature_type: str
    input_dim: int
    hidden_dim: int
    n_classes: int
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    idx_to_label: Dict[int, str]
    evaluation_split: Optional[AnnEvaluationSplit] = None
    extraction_config: Optional[Dict] = None
    extraction_assumptions: Tuple[str, ...] = ()

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        p = _softmax(z2)
        return z1, a1, p

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if X.ndim != 2 or X.shape[1] != self.input_dim:
            raise ValueError("Query vector dimensions do not match the ANN input")
        if not np.all(np.isfinite(X)):
            raise ValueError("ANN query vectors must be finite")
        Xn = (X - self.mean) / (self.std + 1e-12)
        _, _, p = self.forward(Xn)
        return p

    def predict(self, X: np.ndarray) -> np.ndarray:
        p = self.predict_proba(X)
        return np.argmax(p, axis=1)


def train_ann(
    X_train: np.ndarray,
    y_train: np.ndarray,
    idx_to_label: Dict[int, str],
    feature_type: str,
    hidden_dim: int = 64,
    epochs: int = 80,
    lr: float = 0.01,
    batch_size: int = 16,
    seed: int = 13,
    extraction_config: Optional[Dict] = None,
    extraction_assumptions: Tuple[str, ...] = (),
) -> Tuple[AnnModel, Dict[str, List[float]]]:
    """Train a 1-hidden-layer MLP from scratch using SGD."""
    if X_train.size == 0:
        raise ValueError("Empty training set")
    if X_train.ndim != 2:
        raise ValueError("Training features must be a two-dimensional matrix")
    y_train = _validate_class_ids(y_train)
    n_classes = len(idx_to_label)
    if not n_classes or set(idx_to_label) != set(range(n_classes)):
        raise ValueError("Label mapping must contain contiguous class IDs starting at zero")
    if y_train.size != X_train.shape[0] or np.any(y_train >= n_classes):
        raise ValueError("Training class IDs must match the feature rows and label mapping")
    if extraction_config is not None:
        if X_train.shape[1] % 2:
            raise ValueError("ANN input must contain paired feature mean/std values")
        extraction_config = validate_extraction_config(extraction_config, feature_type, X_train.shape[1] // 2)

    rng = np.random.default_rng(seed)
    n, d = X_train.shape

    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    Xn = (X_train - mean) / (std + 1e-12)

    W1 = rng.normal(0.0, 0.05, size=(d, hidden_dim))
    b1 = np.zeros(hidden_dim, dtype=float)
    W2 = rng.normal(0.0, 0.05, size=(hidden_dim, n_classes))
    b2 = np.zeros(n_classes, dtype=float)

    history = {"loss": [], "acc": []}

    for _ in range(max(1, int(epochs))):
        perm = rng.permutation(n)
        X_epoch = Xn[perm]
        y_epoch = y_train[perm]

        for start in range(0, n, max(1, int(batch_size))):
            xb = X_epoch[start:start + batch_size]
            yb = y_epoch[start:start + batch_size]
            m = xb.shape[0]
            if m == 0:
                continue

            z1 = xb @ W1 + b1
            a1 = np.maximum(0.0, z1)
            z2 = a1 @ W2 + b2
            p = _softmax(z2)
            y_one = _one_hot(yb, n_classes)

            dz2 = (p - y_one) / m
            dW2 = a1.T @ dz2
            db2 = np.sum(dz2, axis=0)

            da1 = dz2 @ W2.T
            dz1 = da1 * (z1 > 0.0)
            dW1 = xb.T @ dz1
            db1 = np.sum(dz1, axis=0)

            W2 -= lr * dW2
            b2 -= lr * db2
            W1 -= lr * dW1
            b1 -= lr * db1

        z1_all = Xn @ W1 + b1
        a1_all = np.maximum(0.0, z1_all)
        p_all = _softmax(a1_all @ W2 + b2)
        loss = float(-np.mean(np.log(p_all[np.arange(n), y_train] + 1e-12)))
        pred = np.argmax(p_all, axis=1)
        acc = float(np.mean(pred == y_train))
        history["loss"].append(loss)
        history["acc"].append(acc)

    model = AnnModel(
        feature_type=feature_type,
        input_dim=d,
        hidden_dim=hidden_dim,
        n_classes=n_classes,
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2,
        mean=mean,
        std=std,
        idx_to_label=dict(idx_to_label),
        extraction_config=extraction_config,
        extraction_assumptions=tuple(extraction_assumptions),
    )
    return model, history


def evaluate_ann(model: AnnModel, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute accuracy and cross-entropy."""
    if X.size == 0 or y.size == 0:
        return {"accuracy": 0.0, "loss": float("inf")}
    p = model.predict_proba(X)
    pred = np.argmax(p, axis=1)
    acc = float(np.mean(pred == y))
    loss = float(-np.mean(np.log(p[np.arange(y.shape[0]), y] + 1e-12)))
    return {"accuracy": acc, "loss": loss}


def classify_query_vector(model: AnnModel, vector: np.ndarray) -> Tuple[str, float]:
    """Classify one fixed-size vector and return label/confidence."""
    x = vector.reshape(1, -1).astype(float)
    p = model.predict_proba(x)[0]
    idx = int(np.argmax(p))
    return model.idx_to_label.get(idx, str(idx)), float(p[idx])


def save_ann_model(model: AnnModel, path: str) -> None:
    payload = {
        "feature_type": model.feature_type,
        "input_dim": model.input_dim,
        "hidden_dim": model.hidden_dim,
        "n_classes": model.n_classes,
        "W1": model.W1,
        "b1": model.b1,
        "W2": model.W2,
        "b2": model.b2,
        "mean": model.mean,
        "std": model.std,
        "idx_to_label": model.idx_to_label,
        "extraction_config": model.extraction_config,
        "extraction_assumptions": model.extraction_assumptions,
        "evaluation_split": None if model.evaluation_split is None else {
            "version": model.evaluation_split.version,
            "train_ids": model.evaluation_split.train_ids,
            "test_ids": model.evaluation_split.test_ids,
            "test_ratio": model.evaluation_split.test_ratio,
            "seed": model.evaluation_split.seed,
            "speaker_signature": model.evaluation_split.speaker_signature,
        },
    }
    with gzip.open(path, "wb", compresslevel=5) as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_ann_model(path: str) -> AnnModel:
    with gzip.open(path, "rb") as f:
        p = pickle.load(f)
    split_payload = p.get("evaluation_split")
    split = None
    if split_payload is not None:
        try:
            split = AnnEvaluationSplit(
                train_ids=tuple(split_payload["train_ids"]), test_ids=tuple(split_payload["test_ids"]),
                test_ratio=float(split_payload["test_ratio"]), seed=int(split_payload["seed"]),
                version=split_payload["version"],
                speaker_signature=split_payload.get("speaker_signature"),
            )
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError("Invalid saved ANN evaluation split; retrain the model") from error
    config = p.get("extraction_config")
    if config is not None:
        if int(p["input_dim"]) % 2:
            raise ValueError("Invalid ANN input dimensions for saved extraction settings")
        config = validate_extraction_config(config, p["feature_type"], int(p["input_dim"]) // 2)
    assumptions = p.get("extraction_assumptions", ())
    if not isinstance(assumptions, (list, tuple)) or any(not isinstance(key, str) for key in assumptions):
        raise ValueError("Invalid ANN legacy extraction assumptions")
    return AnnModel(
        feature_type=p["feature_type"],
        input_dim=int(p["input_dim"]),
        hidden_dim=int(p["hidden_dim"]),
        n_classes=int(p["n_classes"]),
        W1=np.array(p["W1"], dtype=float),
        b1=np.array(p["b1"], dtype=float),
        W2=np.array(p["W2"], dtype=float),
        b2=np.array(p["b2"], dtype=float),
        mean=np.array(p["mean"], dtype=float),
        std=np.array(p["std"], dtype=float),
        idx_to_label={int(k): str(v) for k, v in p["idx_to_label"].items()},
        evaluation_split=split,
        extraction_config=config,
        extraction_assumptions=tuple(assumptions),
    )
