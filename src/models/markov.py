"""First-order Markov chain with add-alpha smoothing and popularity fallback."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from src.models.base import (
    ModelError,
    SequenceBatch,
    SequenceRecommender,
    popularity_from_batch,
)


class MarkovChain(SequenceRecommender):
    """``P(i_{t+1} | i_t)`` estimated from consecutive training events."""

    name = "markov"

    def __init__(
        self,
        n_items: int | None = None,
        *,
        alpha: float = 1.0,
        smoothing: float = 1.0,
        fallback: str = "popularity",
    ) -> None:
        if float(alpha) < 0.0:
            raise ModelError("alpha must be non-negative")
        if fallback not in {"popularity", "uniform"}:
            raise ModelError("fallback must be 'popularity' or 'uniform'")
        super().__init__(
            n_items=n_items,
            alpha=float(alpha),
            smoothing=float(smoothing),
            fallback=fallback,
        )
        self.transition_: csr_matrix | None = None
        self.popularity_: np.ndarray | None = None
        self.fallback_distribution_: np.ndarray | None = None

    def _fit(self, batch: SequenceBatch) -> None:
        rows: list[int] = []
        cols: list[int] = []
        for sequence in batch.sequences:
            if sequence.size < 2:
                continue
            rows.extend(int(value) for value in sequence[:-1])
            cols.extend(int(value) for value in sequence[1:])
        if rows:
            data = np.ones(len(rows), dtype=float)
            transition = coo_matrix(
                (data, (np.asarray(rows), np.asarray(cols))),
                shape=(batch.n_items, batch.n_items),
            ).tocsr()
        else:
            transition = coo_matrix((batch.n_items, batch.n_items)).tocsr()

        _, popularity = popularity_from_batch(batch, smoothing=float(self.params["smoothing"]))
        fallback = (
            popularity
            if self.params["fallback"] == "popularity"
            else np.full(batch.n_items, 1.0 / batch.n_items, dtype=float)
        )
        self.transition_ = transition
        self.popularity_ = popularity
        self.fallback_distribution_ = fallback

    def predict_scores(self, history: Sequence[int]) -> np.ndarray:
        self._require_fitted()
        assert self.transition_ is not None
        assert self.fallback_distribution_ is not None
        items = self.history_array(history)
        if items.size == 0:
            return self.fallback_distribution_.copy()

        row = self.transition_.getrow(int(items[-1]))
        if row.nnz == 0:
            return self.fallback_distribution_.copy()

        scores = float(self.params["alpha"]) * self.fallback_distribution_.copy()
        scores[row.indices] += row.data
        if scores.sum() <= 0.0:
            return self.fallback_distribution_.copy()
        return scores


Markov = MarkovChain


def build_markov(**params: Any) -> SequenceRecommender:
    return MarkovChain(**params)
