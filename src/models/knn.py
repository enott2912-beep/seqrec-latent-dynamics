"""Item-based and session-based k-nearest-neighbour recommenders.

The item-item similarity is cosine co-occurrence computed from training
sequences. ``ItemKNN`` scores neighbours of the last item; ``SessionKNN``
aggregates neighbours of all recent session items with positional decay.
Both keep at most ``k_neighbors`` neighbours per item.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.sparse import coo_matrix, diags

from src.models.base import (
    ModelError,
    SequenceBatch,
    SequenceRecommender,
    popularity_from_batch,
)


def _validate_common(
    *,
    k_neighbors: int,
    shrinkage: float,
    max_pair_distance: int | None,
    fallback_weight: float,
) -> None:
    if int(k_neighbors) <= 0:
        raise ModelError("k_neighbors must be positive")
    if float(shrinkage) < 0.0:
        raise ModelError("shrinkage must be non-negative")
    if max_pair_distance is not None and int(max_pair_distance) <= 0:
        raise ModelError("max_pair_distance must be positive or null")
    if float(fallback_weight) < 0.0:
        raise ModelError("fallback_weight must be non-negative")


class ItemKNN(SequenceRecommender):
    """Score candidates by similarity to the last history item."""

    name = "itemknn"

    def __init__(
        self,
        n_items: int | None = None,
        *,
        k_neighbors: int = 100,
        shrinkage: float = 0.0,
        max_pair_distance: int | None = None,
        fallback_weight: float = 0.0,
        smoothing: float = 1.0,
    ) -> None:
        _validate_common(
            k_neighbors=k_neighbors,
            shrinkage=shrinkage,
            max_pair_distance=max_pair_distance,
            fallback_weight=fallback_weight,
        )
        super().__init__(
            n_items=n_items,
            k_neighbors=int(k_neighbors),
            shrinkage=float(shrinkage),
            max_pair_distance=None if max_pair_distance is None else int(max_pair_distance),
            fallback_weight=float(fallback_weight),
            smoothing=float(smoothing),
        )
        self.neighbor_indices_: list[np.ndarray] = []
        self.neighbor_values_: list[np.ndarray] = []
        self.popularity_: np.ndarray | None = None

    def _build_neighbours(self, batch: SequenceBatch) -> None:
        n_items = batch.n_items
        distance = self.params["max_pair_distance"]
        rows: list[int] = []
        cols: list[int] = []
        for sequence in batch.sequences:
            length = sequence.size
            for left in range(length):
                stop = length if distance is None else min(length, left + int(distance) + 1)
                for right in range(left + 1, stop):
                    first = int(sequence[left])
                    second = int(sequence[right])
                    if first == second:
                        continue
                    rows.extend((first, second))
                    cols.extend((second, first))
        if rows:
            data = np.ones(len(rows), dtype=float)
            cooc = coo_matrix(
                (data, (np.asarray(rows), np.asarray(cols))), shape=(n_items, n_items)
            )
            cooc = cooc.tocsr()
        else:
            cooc = coo_matrix((n_items, n_items)).tocsr()

        counts = np.bincount(batch.all_items(), minlength=n_items).astype(float)
        shrinkage = float(self.params["shrinkage"])
        scale = np.zeros(n_items, dtype=float)
        positive = counts + shrinkage > 0.0
        scale[positive] = 1.0 / np.sqrt(counts[positive] + shrinkage)
        similarity = (diags(scale) @ cooc @ diags(scale)).tocsr()
        similarity.setdiag(0.0)
        similarity.eliminate_zeros()

        limit = min(int(self.params["k_neighbors"]), n_items)
        self.neighbor_indices_ = []
        self.neighbor_values_ = []
        for row in range(n_items):
            start, end = similarity.indptr[row], similarity.indptr[row + 1]
            column_ids = similarity.indices[start:end]
            values = similarity.data[start:end]
            if values.size > limit:
                selected = np.argpartition(values, -limit)[-limit:]
                column_ids = column_ids[selected]
                values = values[selected]
            order = np.argsort(-values, kind="stable")
            self.neighbor_indices_.append(column_ids[order].astype(np.int64))
            self.neighbor_values_.append(values[order].astype(float))

    def _fit(self, batch: SequenceBatch) -> None:
        self._build_neighbours(batch)
        _, popularity = popularity_from_batch(batch, smoothing=float(self.params["smoothing"]))
        self.popularity_ = popularity

    def _aggregate(self, history: Sequence[int]) -> np.ndarray:
        self._require_fitted()
        assert self.popularity_ is not None
        scores = np.zeros(self.n_items_, dtype=float)
        items = self.history_array(history)
        if items.size == 0:
            return self.popularity_.copy()
        last = int(items[-1])
        scores[self.neighbor_indices_[last]] += self.neighbor_values_[last]
        scores += float(self.params["fallback_weight"]) * self.popularity_
        return scores

    def predict_scores(self, history: Sequence[int]) -> np.ndarray:
        return self._aggregate(history)


class SessionKNN(ItemKNN):
    """Aggregate item neighbours over a recent session window with decay."""

    name = "sessionknn"

    def __init__(
        self,
        n_items: int | None = None,
        *,
        k_neighbors: int = 100,
        shrinkage: float = 0.0,
        max_pair_distance: int | None = None,
        fallback_weight: float = 0.0,
        smoothing: float = 1.0,
        session_window: int = 20,
        position_decay: float = 0.8,
    ) -> None:
        if int(session_window) <= 0:
            raise ModelError("session_window must be positive")
        if not 0.0 < float(position_decay) <= 1.0:
            raise ModelError("position_decay must be in (0, 1]")
        super().__init__(
            n_items=n_items,
            k_neighbors=k_neighbors,
            shrinkage=shrinkage,
            max_pair_distance=max_pair_distance,
            fallback_weight=fallback_weight,
            smoothing=smoothing,
        )
        self.params["session_window"] = int(session_window)
        self.params["position_decay"] = float(position_decay)

    def predict_scores(self, history: Sequence[int]) -> np.ndarray:
        self._require_fitted()
        assert self.popularity_ is not None
        items = self.history_array(history)
        if items.size == 0:
            return self.popularity_.copy()
        window = int(self.params["session_window"])
        items = items[-window:]
        decay = float(self.params["position_decay"])
        weights = np.power(decay, np.arange(items.size - 1, -1, -1, dtype=float))
        scores = np.zeros(self.n_items_, dtype=float)
        for item, weight in zip(items, weights, strict=True):
            neighbours = self.neighbor_indices_[int(item)]
            if neighbours.size:
                scores[neighbours] += weight * self.neighbor_values_[int(item)]
        scores += float(self.params["fallback_weight"]) * self.popularity_
        return scores


def build_knn(variant: str = "itemknn", **params: object) -> SequenceRecommender:
    normalized = variant.strip().lower()
    if normalized in {"itemknn", "item-knn", "knn"}:
        return ItemKNN(**params)  # type: ignore[arg-type]
    if normalized in {"sessionknn", "session-knn", "sknn"}:
        return SessionKNN(**params)  # type: ignore[arg-type]
    raise ModelError(f"Unknown kNN variant: {variant!r}")
