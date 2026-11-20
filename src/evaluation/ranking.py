"""Full-catalog ranking metrics with an explicit repeat policy.

All metrics are computed against the entire item catalog. Sampled negatives
are deliberately not supported here: if a caller wants sampled evaluation, it
must be a separate, clearly marked mode (see the protocol in ``PLAN.md``).

The target is a single relevant item, so ``Recall@K`` equals ``HR@K`` and
``NDCG@K`` uses an ideal DCG of 1. Ties are resolved optimistically: the rank
of the target is ``1 + #items with a strictly higher score``.

``repeat_policy`` controls what happens to items the user already saw:

* ``"allow"`` – repeats remain candidates (default protocol);
* ``"exclude"`` – history items are removed from the candidate list. If the
  target itself is a repeat it is removed as well and receives the worst rank,
  which is the usual interpretation of an "exclude repeats" protocol.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_KS = (10, 100)
REPEAT_POLICIES = ("allow", "exclude")


class RankingError(ValueError):
    """Raised for malformed scores, targets or repeat-policy values."""


@dataclass(frozen=True)
class RankingReport:
    """Aggregate metrics plus per-user values for later bootstrap/Wilcoxon."""

    metrics: dict[str, float]
    per_user: pd.DataFrame
    ks: tuple[int, ...]

    def as_dict(self) -> dict[str, float]:
        return dict(self.metrics)


def _as_scores(scores: np.ndarray | Sequence[float] | Sequence[Sequence[float]]) -> np.ndarray:
    array = np.asarray(scores, dtype=float)
    if array.ndim not in (1, 2):
        raise RankingError("scores must be one- or two-dimensional")
    if np.isnan(array).any():
        raise RankingError("scores contain NaN")
    return array


def _check_policy(policy: str) -> str:
    if policy not in REPEAT_POLICIES:
        raise RankingError(f"repeat_policy must be one of {REPEAT_POLICIES}, got {policy!r}")
    return policy


def _check_k(k: int) -> int:
    if int(k) <= 0:
        raise RankingError("K must be positive")
    return int(k)


def mask_history_scores(
    scores: np.ndarray,
    history: Iterable[int] | None,
    *,
    repeat_policy: str = "allow",
) -> np.ndarray:
    """Return a copy of *scores* with history items masked when repeats are excluded."""

    policy = _check_policy(repeat_policy)
    array = _as_scores(scores)
    if policy == "allow" or history is None:
        return array.copy()
    masked = array.copy()
    items = np.asarray(list(history), dtype=np.int64)
    items = items[(items >= 0) & (items < masked.shape[-1])]
    if items.size:
        if masked.ndim == 1:
            masked[np.unique(items)] = -np.inf
        else:  # pragma: no cover - batch masking is handled in evaluate_ranking
            masked[:, np.unique(items)] = -np.inf
    return masked


def rank_of_target(scores: np.ndarray | Sequence[float], target: int) -> int:
    """One-based optimistic rank of *target*."""

    array = _as_scores(scores)
    if array.ndim != 1:
        raise RankingError("rank_of_target expects a one-dimensional score array")
    if not 0 <= int(target) < array.size:
        raise RankingError(f"target {target} is outside the catalog of size {array.size}")
    target_score = array[int(target)]
    if np.isneginf(target_score):
        return int(array.size + 1)
    return int(1 + np.count_nonzero(array > target_score))


def recall_at_k(scores: np.ndarray | Sequence[float], target: int, k: int) -> float:
    return float(rank_of_target(scores, target) <= _check_k(k))


def ndcg_at_k(scores: np.ndarray | Sequence[float], target: int, k: int) -> float:
    rank = rank_of_target(scores, target)
    if rank > _check_k(k):
        return 0.0
    return float(1.0 / np.log2(rank + 1.0))


def reciprocal_rank(scores: np.ndarray | Sequence[float], target: int) -> float:
    return float(1.0 / rank_of_target(scores, target))


def top_k_indices(scores: np.ndarray | Sequence[float], k: int) -> np.ndarray:
    """Indices of the top-*k* items (stable for ties)."""

    array = _as_scores(scores)
    if array.ndim != 1:
        raise RankingError("top_k_indices expects a one-dimensional score array")
    k = _check_k(k)
    k = min(k, array.size)
    order = np.argsort(-array, kind="stable")
    return order[:k]


def coverage_at_k(
    scores: np.ndarray | Sequence[Sequence[float]],
    k: int,
    *,
    histories: Sequence[Iterable[int]] | None = None,
    repeat_policy: str = "allow",
    n_items: int | None = None,
) -> float:
    """Share of the catalog that appears in at least one user's top-K list."""

    array = _as_scores(scores)
    if array.ndim != 2:
        raise RankingError("coverage_at_k expects a two-dimensional score matrix")
    policy = _check_policy(repeat_policy)
    k = _check_k(k)
    if histories is not None and len(histories) != array.shape[0]:
        raise RankingError("histories must have one entry per user")
    if n_items is None:
        n_items = array.shape[1]
    if n_items <= 0:
        raise RankingError("n_items must be positive")

    recommended: set[int] = set()
    for user in range(array.shape[0]):
        history = None if histories is None else histories[user]
        row = mask_history_scores(array[user], history, repeat_policy=policy)
        recommended.update(int(item) for item in top_k_indices(row, k))
    return len(recommended) / float(n_items)


def evaluate_ranking(
    scores: np.ndarray | Sequence[Sequence[float]],
    targets: Sequence[int] | np.ndarray,
    *,
    ks: Sequence[int] = DEFAULT_KS,
    user_ids: Sequence[Any] | None = None,
    histories: Sequence[Iterable[int]] | None = None,
    repeat_policy: str = "allow",
    n_items: int | None = None,
) -> RankingReport:
    """Compute per-user and aggregate ranking metrics on the full catalog."""

    array = _as_scores(scores)
    if array.ndim != 2:
        raise RankingError("evaluate_ranking expects a user x item score matrix")
    policy = _check_policy(repeat_policy)
    k_values = tuple(dict.fromkeys(_check_k(k) for k in ks))
    target_array = np.asarray(targets, dtype=np.int64).ravel()
    n_users, catalog = array.shape
    if target_array.size != n_users:
        raise RankingError("targets must have one entry per user")
    if not (target_array >= 0).all() or not (target_array < catalog).all():
        raise RankingError("targets contain indices outside the catalog")
    if histories is not None and len(histories) != n_users:
        raise RankingError("histories must have one entry per user")
    if user_ids is not None and len(user_ids) != n_users:
        raise RankingError("user_ids must have one entry per user")
    if n_users == 0:
        raise RankingError("No users to evaluate")
    if n_items is None:
        n_items = catalog

    rows: list[dict[str, Any]] = []
    for user in range(n_users):
        history = None if histories is None else histories[user]
        row = mask_history_scores(array[user], history, repeat_policy=policy)
        rank = rank_of_target(row, int(target_array[user]))
        record: dict[str, Any] = {
            "user_id": user if user_ids is None else user_ids[user],
            "target_item_idx": int(target_array[user]),
            "rank": rank,
            "reciprocal_rank": 1.0 / rank,
        }
        for k in k_values:
            record[f"recall@{k}"] = float(rank <= k)
            record[f"ndcg@{k}"] = 0.0 if rank > k else float(1.0 / np.log2(rank + 1.0))
        rows.append(record)

    per_user = pd.DataFrame(rows)
    metrics: dict[str, float] = {"mrr": float(per_user["reciprocal_rank"].mean())}
    for k in k_values:
        metrics[f"recall@{k}"] = float(per_user[f"recall@{k}"].mean())
        metrics[f"ndcg@{k}"] = float(per_user[f"ndcg@{k}"].mean())
        metrics[f"coverage@{k}"] = coverage_at_k(
            array,
            k,
            histories=histories,
            repeat_policy=policy,
            n_items=n_items,
        )
    metrics["n_users"] = float(n_users)
    return RankingReport(metrics=metrics, per_user=per_user, ks=k_values)
