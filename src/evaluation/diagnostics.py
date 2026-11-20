"""Likelihood and point-prediction diagnostics.

These are auxiliary metrics: they complement ranking metrics and are useful for
sanity checks (e.g. a model with low NLL but poor Recall@K is overconfident on
the wrong tail). Probabilities must be full-catalog distributions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class DiagnosticError(ValueError):
    """Raised for malformed probability matrices or targets."""


@dataclass(frozen=True)
class DiagnosticReport:
    metrics: dict[str, float]
    per_user: pd.DataFrame

    def as_dict(self) -> dict[str, float]:
        return dict(self.metrics)


def _as_probabilities(
    probabilities: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
) -> np.ndarray:
    array = np.asarray(probabilities, dtype=float)
    if array.ndim not in (1, 2):
        raise DiagnosticError("probabilities must be one- or two-dimensional")
    if np.isnan(array).any():
        raise DiagnosticError("probabilities contain NaN")
    if (array < 0.0).any():
        raise DiagnosticError("probabilities must be non-negative")
    if array.ndim == 1:
        array = array[None, :]
    if array.shape[0] == 0:
        raise DiagnosticError("No rows to evaluate")
    return array


def _as_targets(targets: Sequence[int] | np.ndarray, n_rows: int, n_items: int) -> np.ndarray:
    array = np.asarray(targets, dtype=np.int64).ravel()
    if array.size != n_rows:
        raise DiagnosticError("targets must have one entry per row")
    if not (array >= 0).all() or not (array < n_items).all():
        raise DiagnosticError("targets contain indices outside the catalog")
    return array


def negative_log_likelihood(
    probabilities: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    targets: Sequence[int] | np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Per-row ``-log p(target)`` with clipping to avoid infinities."""

    array = _as_probabilities(probabilities)
    target_array = _as_targets(targets, array.shape[0], array.shape[1])
    if eps <= 0.0:
        raise DiagnosticError("eps must be positive")
    selected = array[np.arange(array.shape[0]), target_array]
    return -np.log(np.clip(selected, eps, None))


def top1_accuracy(
    scores: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    targets: Sequence[int] | np.ndarray,
) -> float:
    """Fraction of rows whose highest-scoring item is the target."""

    array = np.asarray(scores, dtype=float)
    if array.ndim not in (1, 2):
        raise DiagnosticError("scores must be one- or two-dimensional")
    if array.ndim == 1:
        array = array[None, :]
    if np.isnan(array).any():
        raise DiagnosticError("scores contain NaN")
    target_array = _as_targets(targets, array.shape[0], array.shape[1])
    predicted = np.argmax(array, axis=1)
    return float(np.mean(predicted == target_array))


def evaluate_diagnostics(
    probabilities: np.ndarray | Sequence[Sequence[float]],
    targets: Sequence[int] | np.ndarray,
    *,
    scores: np.ndarray | Sequence[Sequence[float]] | None = None,
    user_ids: Sequence[Any] | None = None,
    eps: float = 1e-12,
) -> DiagnosticReport:
    """Return mean NLL and Top-1 accuracy with per-user values.

    ``scores`` defaults to ``probabilities``; pass raw logits separately when
    the argmax of the probability matrix differs (e.g. after temperature
    scaling).
    """

    probs = _as_probabilities(probabilities)
    target_array = _as_targets(targets, probs.shape[0], probs.shape[1])
    if user_ids is not None and len(user_ids) != probs.shape[0]:
        raise DiagnosticError("user_ids must have one entry per row")
    score_array = probs if scores is None else np.asarray(scores, dtype=float)
    if score_array.ndim == 1:
        score_array = score_array[None, :]
    if score_array.shape != probs.shape:
        raise DiagnosticError("scores must have the same shape as probabilities")
    if np.isnan(score_array).any():
        raise DiagnosticError("scores contain NaN")

    nll = negative_log_likelihood(probs, target_array, eps=eps)
    predicted = np.argmax(score_array, axis=1)
    per_user = pd.DataFrame(
        {
            "user_id": np.arange(probs.shape[0]) if user_ids is None else list(user_ids),
            "target_item_idx": target_array,
            "predicted_item_idx": predicted,
            "nll": nll,
            "top1": (predicted == target_array).astype(float),
        }
    )
    metrics = {
        "nll": float(per_user["nll"].mean()),
        "top1_accuracy": float(per_user["top1"].mean()),
    }
    return DiagnosticReport(metrics=metrics, per_user=per_user)
