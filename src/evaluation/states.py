"""Hidden-state recovery metrics and HMM primitives.

State labels are arbitrary non-negative integers. Before accuracy and
macro-F1 are computed, predicted labels are mapped to true labels with the
Hungarian algorithm; ARI and NMI are permutation-invariant by construction.

The module also provides generic discrete-HMM primitives (Viterbi, forward
filtering, forward-backward) that are reused by the HMM model in stage 4.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp


class StateError(ValueError):
    """Raised for malformed state labels or HMM parameters."""


@dataclass(frozen=True)
class StateMetrics:
    """Result of comparing predicted states with ground-truth states."""

    mapping: dict[int, int]
    accuracy: float
    macro_f1: float
    ari: float
    nmi: float
    confusion: np.ndarray
    true_labels: tuple[int, ...]
    predicted_labels: tuple[int, ...]
    n_samples: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "ari": self.ari,
            "nmi": self.nmi,
            "n_samples": self.n_samples,
            "mapping": dict(self.mapping),
        }


@dataclass(frozen=True)
class LinearProbe:
    """Closed-form ridge linear probe with train-set standardization."""

    weights: np.ndarray
    classes: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    alpha: float

    def predict(self, features: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        matrix = _as_features(features)
        if matrix.shape[1] != self.mean.size:
            raise StateError("features have the wrong number of dimensions")
        standardized = (matrix - self.mean) / self.std
        design = np.hstack([standardized, np.ones((standardized.shape[0], 1))])
        indices = np.argmax(design @ self.weights, axis=1)
        return self.classes[indices]


def _as_labels(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.int64).ravel()
    if (array < 0).any():
        raise StateError(f"{name} must contain non-negative integer labels")
    return array


def _as_features(features: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    array = np.asarray(features, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise StateError("features must be one- or two-dimensional")
    if np.isnan(array).any():
        raise StateError("features contain NaN")
    return array


def contingency_matrix(
    true_states: Sequence[int] | np.ndarray,
    predicted_states: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """Counts with rows = true labels and columns = predicted labels."""

    true = _as_labels(true_states, "true_states")
    predicted = _as_labels(predicted_states, "predicted_states")
    if true.size != predicted.size:
        raise StateError("true and predicted states must have the same length")
    true_labels = tuple(int(value) for value in np.unique(true))
    predicted_labels = tuple(int(value) for value in np.unique(predicted))
    true_index = {label: index for index, label in enumerate(true_labels)}
    predicted_index = {label: index for index, label in enumerate(predicted_labels)}
    counts = np.zeros((len(true_labels), len(predicted_labels)), dtype=np.int64)
    for true_value, predicted_value in zip(true, predicted, strict=True):
        counts[true_index[int(true_value)], predicted_index[int(predicted_value)]] += 1
    return counts, true_labels, predicted_labels


def _comb2(values: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    return values * (values - 1.0) / 2.0


def adjusted_rand_index(
    true_states: Sequence[int] | np.ndarray,
    predicted_states: Sequence[int] | np.ndarray,
) -> float:
    """Adjusted Rand index (permutation-invariant)."""

    counts, _, _ = contingency_matrix(true_states, predicted_states)
    n_samples = int(counts.sum())
    if n_samples < 2:
        return 1.0
    sum_cells = float(_comb2(counts).sum())
    row_sums = counts.sum(axis=1)
    col_sums = counts.sum(axis=0)
    sum_rows = float(_comb2(row_sums).sum())
    sum_cols = float(_comb2(col_sums).sum())
    total = float(_comb2(np.array([n_samples]))[0])
    expected = sum_rows * sum_cols / total if total else 0.0
    maximum = 0.5 * (sum_rows + sum_cols)
    if maximum == expected:
        return 1.0 if sum_cells == maximum else 0.0
    return float((sum_cells - expected) / (maximum - expected))


def _entropy(counts: np.ndarray, total: int) -> float:
    if total == 0:
        return 0.0
    probabilities = counts[counts > 0] / total
    return float(-(probabilities * np.log(probabilities)).sum())


def normalized_mutual_info(
    true_states: Sequence[int] | np.ndarray,
    predicted_states: Sequence[int] | np.ndarray,
) -> float:
    """NMI normalized by the arithmetic mean of the two entropies."""

    counts, _, _ = contingency_matrix(true_states, predicted_states)
    n_samples = int(counts.sum())
    if n_samples == 0:
        return 0.0
    row_sums = counts.sum(axis=1)
    col_sums = counts.sum(axis=0)
    mutual = 0.0
    for row in range(counts.shape[0]):
        for col in range(counts.shape[1]):
            value = counts[row, col]
            if value == 0:
                continue
            joint = value / n_samples
            mutual += joint * np.log(value * n_samples / (row_sums[row] * col_sums[col]))
    denominator = 0.5 * (_entropy(row_sums, n_samples) + _entropy(col_sums, n_samples))
    if denominator == 0.0:
        return 1.0
    return float(np.clip(mutual / denominator, 0.0, 1.0))


def _macro_f1(true: np.ndarray, aligned: np.ndarray) -> float:
    labels = np.unique(true)
    scores: list[float] = []
    for label in labels:
        true_positive = float(np.sum((true == label) & (aligned == label)))
        false_positive = float(np.sum((true != label) & (aligned == label)))
        false_negative = float(np.sum((true == label) & (aligned != label)))
        denominator = 2.0 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0.0 else 2.0 * true_positive / denominator)
    return float(np.mean(scores)) if scores else 0.0


def evaluate_states(
    true_states: Sequence[int] | np.ndarray,
    predicted_states: Sequence[int] | np.ndarray,
) -> StateMetrics:
    """Hungarian-matched accuracy/macro-F1 plus ARI, NMI and confusion matrix."""

    true = _as_labels(true_states, "true_states")
    predicted = _as_labels(predicted_states, "predicted_states")
    if true.size != predicted.size:
        raise StateError("true and predicted states must have the same length")
    if true.size == 0:
        raise StateError("No states to evaluate")

    counts, true_labels, predicted_labels = contingency_matrix(true, predicted)
    row_indices, col_indices = linear_sum_assignment(-counts)
    mapping = {
        int(predicted_labels[col]): int(true_labels[row])
        for row, col in zip(row_indices, col_indices, strict=True)
    }
    aligned = np.full(predicted.shape, fill_value=-1, dtype=np.int64)
    for predicted_label, true_label in mapping.items():
        aligned[predicted == predicted_label] = true_label

    return StateMetrics(
        mapping=mapping,
        accuracy=float(np.mean(aligned == true)),
        macro_f1=_macro_f1(true, aligned),
        ari=adjusted_rand_index(true, predicted),
        nmi=normalized_mutual_info(true, predicted),
        confusion=counts,
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        n_samples=int(true.size),
    )


def _as_log_matrix(values: np.ndarray | Sequence[Sequence[float]], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise StateError(f"{name} must be two-dimensional")
    if np.isnan(array).any():
        raise StateError(f"{name} contains NaN")
    return array


def _as_log_vector(values: np.ndarray | Sequence[float], name: str, size: int) -> np.ndarray:
    array = np.asarray(values, dtype=float).ravel()
    if array.size != size:
        raise StateError(f"{name} must have length {size}")
    if np.isnan(array).any():
        raise StateError(f"{name} contains NaN")
    return array


def viterbi(
    log_start: Sequence[float] | np.ndarray,
    log_transition: Sequence[Sequence[float]] | np.ndarray,
    log_emission: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Most likely state path for a discrete HMM (inputs are log-probabilities)."""

    transition = _as_log_matrix(log_transition, "log_transition")
    emission = _as_log_matrix(log_emission, "log_emission")
    n_states = transition.shape[0]
    if transition.shape != (n_states, n_states):
        raise StateError("log_transition must be square")
    start = _as_log_vector(log_start, "log_start", n_states)
    if emission.shape[1] != n_states or emission.shape[0] == 0:
        raise StateError("log_emission must have shape (time, n_states)")

    time_steps = emission.shape[0]
    scores = np.empty((time_steps, n_states), dtype=float)
    backpointers = np.zeros((time_steps, n_states), dtype=np.int64)
    scores[0] = start + emission[0]
    for step in range(1, time_steps):
        candidates = scores[step - 1][:, None] + transition
        backpointers[step] = np.argmax(candidates, axis=0)
        scores[step] = candidates[backpointers[step], np.arange(n_states)] + emission[step]

    path = np.empty(time_steps, dtype=np.int64)
    path[-1] = int(np.argmax(scores[-1]))
    for step in range(time_steps - 1, 0, -1):
        path[step - 1] = backpointers[step, path[step]]
    return path


def forward_filter(
    log_start: Sequence[float] | np.ndarray,
    log_transition: Sequence[Sequence[float]] | np.ndarray,
    log_emission: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, float]:
    """Filtered posteriors ``P(s_t | observations[:t])`` and the log-likelihood."""

    transition = _as_log_matrix(log_transition, "log_transition")
    emission = _as_log_matrix(log_emission, "log_emission")
    n_states = transition.shape[0]
    start = _as_log_vector(log_start, "log_start", n_states)
    if emission.shape[1] != n_states or emission.shape[0] == 0:
        raise StateError("log_emission must have shape (time, n_states)")

    time_steps = emission.shape[0]
    log_alpha = np.empty((time_steps, n_states), dtype=float)
    log_alpha[0] = start + emission[0]
    normalizer = logsumexp(log_alpha[0])
    if not np.isfinite(normalizer):
        raise StateError("Observation sequence has zero probability")
    log_alpha[0] -= normalizer
    log_likelihood = float(normalizer)

    for step in range(1, time_steps):
        prior = logsumexp(log_alpha[step - 1][:, None] + transition, axis=0)
        log_alpha[step] = prior + emission[step]
        normalizer = logsumexp(log_alpha[step])
        if not np.isfinite(normalizer):
            raise StateError("Observation sequence has zero probability")
        log_alpha[step] -= normalizer
        log_likelihood += float(normalizer)
    return np.exp(log_alpha), log_likelihood


def forward_backward(
    start: Sequence[float] | np.ndarray,
    transition: Sequence[Sequence[float]] | np.ndarray,
    emission: Sequence[Sequence[float]] | np.ndarray,
    *,
    eps: float = 1e-300,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Scaled forward-backward for EM.

    ``emission`` is ``(time, n_states)``; returns smoothed marginals
    ``gamma``, the summed expected transition counts and the log-likelihood.
    """

    initial = np.asarray(start, dtype=float).ravel()
    matrix = np.asarray(transition, dtype=float)
    emissions = np.asarray(emission, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise StateError("transition must be square")
    n_states = matrix.shape[0]
    if initial.size != n_states:
        raise StateError("start must have length n_states")
    if emissions.ndim != 2 or emissions.shape[1] != n_states or emissions.shape[0] == 0:
        raise StateError("emission must have shape (time, n_states)")
    if eps <= 0.0:
        raise StateError("eps must be positive")

    time_steps = emissions.shape[0]
    alpha = np.empty((time_steps, n_states), dtype=float)
    scale = np.empty(time_steps, dtype=float)
    alpha[0] = initial * np.clip(emissions[0], eps, None)
    scale[0] = alpha[0].sum()
    if scale[0] <= 0.0:
        raise StateError("Observation sequence has zero probability")
    alpha[0] /= scale[0]

    for step in range(1, time_steps):
        alpha[step] = (alpha[step - 1] @ matrix) * np.clip(emissions[step], eps, None)
        scale[step] = alpha[step].sum()
        if scale[step] <= 0.0:
            raise StateError("Observation sequence has zero probability")
        alpha[step] /= scale[step]

    beta = np.ones((time_steps, n_states), dtype=float)
    for step in range(time_steps - 2, -1, -1):
        beta[step] = (matrix @ (np.clip(emissions[step + 1], eps, None) * beta[step + 1])) / scale[
            step + 1
        ]

    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)

    transition_counts = np.zeros((n_states, n_states), dtype=float)
    for step in range(time_steps - 1):
        expected = (
            alpha[step][:, None]
            * matrix
            * (np.clip(emissions[step + 1], eps, None) * beta[step + 1])[None, :]
        )
        transition_counts += expected / scale[step + 1]

    log_likelihood = float(np.log(scale).sum())
    return gamma, transition_counts, log_likelihood


def fit_linear_probe(
    features: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[int] | np.ndarray,
    *,
    alpha: float = 1.0,
) -> LinearProbe:
    """Fit a ridge linear probe (one-hot least squares) on ``h_t -> s_t``."""

    matrix = _as_features(features)
    target = _as_labels(labels, "labels")
    if matrix.shape[0] != target.size:
        raise StateError("features and labels must have the same number of rows")
    if matrix.shape[0] == 0:
        raise StateError("No samples to fit")
    if alpha <= 0.0:
        raise StateError("alpha must be positive")

    classes = np.unique(target)
    class_index = {int(label): index for index, label in enumerate(classes)}
    one_hot = np.zeros((target.size, classes.size), dtype=float)
    for row, label in enumerate(target):
        one_hot[row, class_index[int(label)]] = 1.0

    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    design = np.hstack([(matrix - mean) / std, np.ones((matrix.shape[0], 1))])
    gram = design.T @ design + alpha * np.eye(design.shape[1])
    weights = np.linalg.solve(gram, design.T @ one_hot)
    return LinearProbe(weights=weights, classes=classes, mean=mean, std=std, alpha=float(alpha))


def linear_probe_accuracy(
    train_features: np.ndarray | Sequence[Sequence[float]],
    train_labels: Sequence[int] | np.ndarray,
    test_features: np.ndarray | Sequence[Sequence[float]],
    test_labels: Sequence[int] | np.ndarray,
    *,
    alpha: float = 1.0,
) -> float:
    """Fit on train features and report accuracy on test features."""

    probe = fit_linear_probe(train_features, train_labels, alpha=alpha)
    predicted = probe.predict(test_features)
    target = _as_labels(test_labels, "test_labels")
    if predicted.size != target.size:
        raise StateError("test features and labels must have the same number of rows")
    return float(np.mean(predicted == target))
