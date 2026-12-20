"""HMM-based recognition backends (discrete and continuous)."""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import numpy as np


def _left_right_mask(n_states: int) -> np.ndarray:
    mask = np.zeros((n_states, n_states), dtype=float)
    for i in range(n_states):
        mask[i, i] = 1.0
        if i + 1 < n_states:
            mask[i, i + 1] = 1.0
    return mask


def _row_normalize(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    den = np.sum(mat, axis=1, keepdims=True)
    den[den < eps] = 1.0
    return mat / den


def _kmeans_codebook(vectors: np.ndarray, k: int, max_iters: int = 30, seed: int = 13) -> np.ndarray:
    """Learn vector codebook by k-means."""
    n, d = vectors.shape
    k = max(2, min(k, n))
    rng = np.random.default_rng(seed)
    centers = vectors[rng.choice(n, size=k, replace=False)].copy()

    for _ in range(max_iters):
        dists = np.sum((vectors[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for j in range(k):
            pts = vectors[labels == j]
            if pts.size > 0:
                new_centers[j] = np.mean(pts, axis=0)
        if np.allclose(new_centers, centers, atol=1e-6):
            centers = new_centers
            break
        centers = new_centers
    return centers


def _prepare_discrete_training(
    sequences_by_label: Dict[str, List[np.ndarray]], codebook_size: int,
) -> Tuple[Dict[str, List[np.ndarray]], Optional[np.ndarray]]:
    """Fit the shared codebook only on utterances eligible for HMM training."""
    eligible = {}
    for label, sequences in sequences_by_label.items():
        valid = [sequence for sequence in sequences if sequence.size and len(sequence) >= 2]
        if valid:
            eligible[label] = valid
    if not eligible:
        return eligible, None

    frames = np.concatenate([sequence for seqs in eligible.values() for sequence in seqs], axis=0)
    return eligible, _kmeans_codebook(frames, k=codebook_size)


def _quantize_sequence(seq: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    dists = np.sum((seq[:, None, :] - codebook[None, :, :]) ** 2, axis=2)
    return np.argmin(dists, axis=1).astype(int)


def _discrete_forward(obs: np.ndarray, pi: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    t_len = len(obs)
    alpha = np.zeros((t_len, len(pi)), dtype=float)
    c = np.zeros(t_len, dtype=float)
    if not t_len:
        return alpha, c, 0.0

    for t, symbol in enumerate(obs):
        prediction = pi if t == 0 else alpha[t - 1] @ a
        alpha[t] = prediction * b[:, symbol]
        c[t] = np.sum(alpha[t])
        if c[t] <= 0 or not np.isfinite(c[t]):
            return alpha, c, float("-inf")
        alpha[t] /= c[t]
    return alpha, c, float(np.log(c).sum())


def _discrete_backward(obs: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    beta = np.zeros((len(obs), a.shape[0]), dtype=float)
    if len(obs):
        beta[-1] = 1.0
    for t in range(len(obs) - 2, -1, -1):
        beta[t] = ((a * b[:, obs[t + 1]][None, :]) @ beta[t + 1]) / c[t + 1]
    return beta


def _train_discrete_hmm(
    obs_sequences: List[np.ndarray],
    n_states: int,
    n_symbols: int,
    n_iters: int,
) -> Dict[str, np.ndarray]:
    """Train left-right discrete HMM using Baum-Welch."""
    n_states = max(2, n_states)
    mask = _left_right_mask(n_states)

    pi = np.zeros(n_states, dtype=float)
    pi[0] = 1.0

    a = np.zeros((n_states, n_states), dtype=float)
    for i in range(n_states):
        if i == n_states - 1:
            a[i, i] = 1.0
        else:
            a[i, i] = 0.6
            a[i, i + 1] = 0.4

    b = np.full((n_states, n_symbols), 1.0 / n_symbols, dtype=float)

    for _ in range(max(1, n_iters)):
        pi_acc = np.zeros_like(pi)
        a_num = np.zeros_like(a)
        a_den = np.zeros(n_states, dtype=float)
        b_num = np.zeros_like(b)
        b_den = np.zeros(n_states, dtype=float)

        for obs in obs_sequences:
            if len(obs) < 2:
                continue
            alpha, c, likelihood = _discrete_forward(obs, pi, a, b)
            if not np.isfinite(likelihood):
                continue
            beta = _discrete_backward(obs, a, b, c)
            gamma = alpha * beta
            gamma /= np.sum(gamma, axis=1, keepdims=True) + 1e-12

            pi_acc += gamma[0]

            for t in range(len(obs) - 1):
                xi = (
                    alpha[t][:, None]
                    * a
                    * b[:, obs[t + 1]][None, :]
                    * beta[t + 1][None, :]
                )
                xi_sum = np.sum(xi) + 1e-12
                xi /= xi_sum
                a_num += xi
                a_den += gamma[t]

            for t, o_t in enumerate(obs):
                b_num[:, o_t] += gamma[t]
                b_den += gamma[t]

        if np.sum(pi_acc) > 0:
            pi = pi_acc / (np.sum(pi_acc) + 1e-12)
        for i in range(n_states):
            if a_den[i] > 0:
                a[i] = a_num[i] / (a_den[i] + 1e-12)
        a = _row_normalize((a + 1e-12) * mask)

        for i in range(n_states):
            if b_den[i] > 0:
                b[i] = b_num[i] / (b_den[i] + 1e-12)
        b = _row_normalize(b + 1e-12)

    return {"pi": pi, "a": a, "b": b}


def _score_discrete(obs: np.ndarray, model: Dict[str, np.ndarray]) -> float:
    _, _, ll = _discrete_forward(obs, model["pi"], model["a"], model["b"])
    return ll


def _logsumexp(values: np.ndarray, axis: Optional[int] = None, keepdims: bool = False) -> np.ndarray:
    """Handwritten log-sum-exp, including slices with only impossible events."""
    maximum = np.max(values, axis=axis, keepdims=True)
    offset = np.where(np.isfinite(maximum), maximum, 0.0)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        result = offset + np.log(np.sum(np.exp(values - offset), axis=axis, keepdims=True))
    result = np.where(np.isfinite(maximum), result, maximum)
    return result if keepdims else np.squeeze(result, axis=axis)


def _log_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """Keep zero probabilities exactly impossible instead of adding epsilon."""
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("HMM probabilities must be finite and nonnegative")
    with np.errstate(divide="ignore"):
        return np.log(probabilities)


def _normalize_log_weights(log_weights: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
    """Exponentiate only normalized relative weights; impossible slices stay zero."""
    normalizer = _logsumexp(log_weights, axis=axis, keepdims=True)
    offset = np.where(np.isfinite(normalizer), normalizer, 0.0)
    with np.errstate(under="ignore"):
        return np.exp(log_weights - offset)


def _gaussian_diag_logpdf(x: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Compute diagonal Gaussian log densities directly, never via tiny PDFs."""
    if x.ndim != 2 or mu.ndim != 2 or var.shape != mu.shape or x.shape[1] != mu.shape[1]:
        raise ValueError("Gaussian feature dimensions and parameter shapes must match")
    if not all(np.isfinite(value).all() for value in (x, mu, var)) or np.any(var <= 0):
        raise ValueError("Gaussian inputs must be finite and variances strictly positive")
    log_det = np.sum(np.log(var), axis=1)
    with np.errstate(over="ignore"):
        standardized = (x[:, None, :] - mu[None, :, :]) / np.sqrt(var)[None, :, :]
        maha = np.sum(standardized ** 2, axis=2)
    d = x.shape[1]
    return -0.5 * (d * np.log(2 * np.pi) + log_det[None, :] + maha)


def _continuous_forward(x: np.ndarray, pi: np.ndarray, a: np.ndarray, mu: np.ndarray, var: np.ndarray):
    """Return normalized log-alpha, log scales, log emissions, and log likelihood."""
    log_b = _gaussian_diag_logpdf(x, mu, var)
    t_len, n = log_b.shape
    if pi.shape != (n,) or a.shape != (n, n):
        raise ValueError("HMM state probabilities and emission parameters must match")
    log_pi, log_a = _log_probabilities(pi), _log_probabilities(a)
    log_alpha = np.full((t_len, n), -np.inf)
    log_c = np.full(t_len, -np.inf)
    if t_len == 0:
        return log_alpha, log_c, log_b, float("-inf")

    log_alpha[0] = log_pi + log_b[0]
    log_c[0] = _logsumexp(log_alpha[0])
    if np.isfinite(log_c[0]):
        log_alpha[0] -= log_c[0]
    for t in range(1, t_len):
        log_alpha[t] = _logsumexp(log_alpha[t - 1, :, None] + log_a, axis=0) + log_b[t]
        log_c[t] = _logsumexp(log_alpha[t])
        if np.isfinite(log_c[t]):
            log_alpha[t] -= log_c[t]
    return log_alpha, log_c, log_b, float(np.sum(log_c))


def _continuous_backward(log_b: np.ndarray, a: np.ndarray, log_c: np.ndarray) -> np.ndarray:
    """Return log-beta using the forward pass's per-frame log normalization."""
    t_len, n = log_b.shape
    log_beta = np.full((t_len, n), -np.inf)
    if t_len == 0:
        return log_beta
    log_a = _log_probabilities(a)
    log_beta[-1] = 0.0
    for t in range(t_len - 2, -1, -1):
        if np.isfinite(log_c[t + 1]):
            log_beta[t] = _logsumexp(
                log_a + log_b[t + 1, None, :] + log_beta[t + 1, None, :], axis=1,
            ) - log_c[t + 1]
    return log_beta


def _init_continuous_params(seqs: List[np.ndarray], n_states: int) -> Tuple[np.ndarray, np.ndarray]:
    d = seqs[0].shape[1]
    buckets = [[] for _ in range(n_states)]
    for seq in seqs:
        t_len = seq.shape[0]
        for s in range(n_states):
            start = int(np.floor(s * t_len / n_states))
            end = int(np.floor((s + 1) * t_len / n_states))
            end = max(end, start + 1)
            end = min(end, t_len)
            buckets[s].append(seq[start:end])

    mu = np.zeros((n_states, d), dtype=float)
    var = np.ones((n_states, d), dtype=float) * 1e-2
    for s in range(n_states):
        chunk = np.concatenate(buckets[s], axis=0) if buckets[s] else np.zeros((1, d))
        mu[s] = np.mean(chunk, axis=0)
        var[s] = np.var(chunk, axis=0) + 1e-3
    return mu, var


def _merge_weighted_moments(
    mean: np.ndarray,
    m2: np.ndarray,
    weight: float,
    frames: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Merge one utterance's weighted mean and centered second moment."""
    batch_weight = float(np.sum(weights))
    if batch_weight <= 0:
        return mean, m2, weight

    # Anchor the batch mean to avoid cancellation with large feature offsets.
    centered = frames - frames[0]
    relative_mean = np.sum(weights[:, None] * centered, axis=0) / batch_weight
    batch_mean = frames[0] + relative_mean
    batch_m2 = np.sum(weights[:, None] * (centered - relative_mean) ** 2, axis=0)
    if weight == 0:
        return batch_mean, batch_m2, batch_weight

    combined_weight = weight + batch_weight
    delta = batch_mean - mean
    combined_mean = mean + delta * (batch_weight / combined_weight)
    # The correction retains variation between utterance means, not just within them.
    combined_m2 = m2 + batch_m2 + delta ** 2 * (weight * batch_weight / combined_weight)
    return combined_mean, combined_m2, combined_weight


def _train_continuous_hmm(
    sequences: List[np.ndarray],
    n_states: int,
    n_iters: int,
) -> Dict[str, np.ndarray]:
    n_states = max(2, n_states)
    d = sequences[0].shape[1]
    mask = _left_right_mask(n_states)

    pi = np.zeros(n_states, dtype=float)
    pi[0] = 1.0

    a = np.zeros((n_states, n_states), dtype=float)
    for i in range(n_states):
        if i == n_states - 1:
            a[i, i] = 1.0
        else:
            a[i, i] = 0.6
            a[i, i + 1] = 0.4

    mu, var = _init_continuous_params(sequences, n_states)

    for _ in range(max(1, n_iters)):
        pi_acc = np.zeros_like(pi)
        a_num = np.zeros_like(a)
        a_den = np.zeros(n_states, dtype=float)
        mu_acc = np.zeros((n_states, d), dtype=float)
        var_num = np.zeros((n_states, d), dtype=float)
        g_den = np.zeros(n_states, dtype=float)

        for x in sequences:
            if x.shape[0] < 2:
                continue
            log_alpha, log_c, log_b, likelihood = _continuous_forward(x, pi, a, mu, var)
            if not np.isfinite(likelihood):
                continue
            log_beta = _continuous_backward(log_b, a, log_c)
            gamma = _normalize_log_weights(log_alpha + log_beta, axis=1)
            pi_acc += gamma[0]

            log_a = _log_probabilities(a)
            for t in range(x.shape[0] - 1):
                log_xi = (
                    log_alpha[t, :, None] + log_a
                    + log_b[t + 1, None, :] + log_beta[t + 1, None, :]
                )
                a_num += _normalize_log_weights(log_xi)
                a_den += gamma[t]

            for s in range(n_states):
                mu_acc[s], var_num[s], g_den[s] = _merge_weighted_moments(
                    mu_acc[s], var_num[s], g_den[s], x, gamma[:, s],
                )

        if np.sum(pi_acc) > 0:
            pi = pi_acc / (np.sum(pi_acc) + 1e-12)

        for i in range(n_states):
            if a_den[i] > 0:
                a[i] = a_num[i] / (a_den[i] + 1e-12)
        a *= mask
        a = _row_normalize(a + 1e-12 * mask)

        for s in range(n_states):
            if g_den[s] > 0:
                mu[s] = mu_acc[s]
                var[s] = np.maximum(var_num[s] / g_den[s], 0.0) + 1e-3

    return {"pi": pi, "a": a, "mu": mu, "var": var}


def _score_continuous(x: np.ndarray, model: Dict[str, np.ndarray]) -> float:
    _, _, _, ll = _continuous_forward(x, model["pi"], model["a"], model["mu"], model["var"])
    return ll


def recognize_with_hmm_discrete(
    sequences_by_label: Dict[str, List[np.ndarray]],
    query: np.ndarray,
    n_states: int = 5,
    codebook_size: int = 32,
    n_iters: int = 10,
) -> Tuple[Optional[str], Optional[float]]:
    """Train per-label discrete HMMs and score query sequence."""
    if query.size == 0:
        return None, None
    eligible, codebook = _prepare_discrete_training(sequences_by_label, codebook_size)
    if codebook is None:
        return None, None

    best_label = None
    best_score = -np.inf

    q_obs = _quantize_sequence(query, codebook)
    n_symbols = codebook.shape[0]

    for label, seqs in eligible.items():
        obs_seqs = [_quantize_sequence(s, codebook) for s in seqs]
        s_states = min(max(2, n_states), max(2, min(len(s) for s in obs_seqs) - 1))
        model = _train_discrete_hmm(obs_seqs, n_states=s_states, n_symbols=n_symbols, n_iters=n_iters)
        score = _score_discrete(q_obs, model)
        if score > best_score:
            best_score = score
            best_label = label

    if best_label is None:
        return None, None
    return best_label, float(best_score)


def recognize_with_hmm_continuous(
    sequences_by_label: Dict[str, List[np.ndarray]],
    query: np.ndarray,
    n_states: int = 5,
    n_iters: int = 10,
) -> Tuple[Optional[str], Optional[float]]:
    """Train per-label continuous Gaussian HMMs and score query sequence."""
    if query.size == 0:
        return None, None

    best_label = None
    best_score = -np.inf

    for label, seqs in sequences_by_label.items():
        seqs_valid = [s for s in seqs if s.shape[0] >= 2]
        if not seqs_valid:
            continue
        s_states = min(max(2, n_states), max(2, min(s.shape[0] for s in seqs_valid) - 1))
        model = _train_continuous_hmm(seqs_valid, n_states=s_states, n_iters=n_iters)
        score = _score_continuous(query, model)
        if score > best_score:
            best_score = score
            best_label = label

    if best_label is None:
        return None, None
    return best_label, float(best_score)
