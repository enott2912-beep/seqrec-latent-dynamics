"""Global popularity baselines: MostPop and DecayPop.

Both models ignore the history at scoring time; DecayPop differs by weighting
training events with an exponential recency kernel. If timestamps are present
the kernel uses seconds, otherwise the position inside each user's sequence.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.models.base import ModelError, SequenceBatch, SequenceRecommender, popularity_from_batch


class MostPopularity(SequenceRecommender):
    """Score every item by its training frequency."""

    name = "mostpop"

    def __init__(self, n_items: int | None = None, *, smoothing: float = 1.0) -> None:
        if smoothing < 0.0:
            raise ModelError("smoothing must be non-negative")
        super().__init__(n_items=n_items, smoothing=float(smoothing))
        self.counts_: np.ndarray | None = None
        self.popularity_: np.ndarray | None = None

    def _fit(self, batch: SequenceBatch) -> None:
        counts, popularity = popularity_from_batch(batch, smoothing=float(self.params["smoothing"]))
        self.counts_ = counts
        self.popularity_ = popularity

    def predict_scores(self, history: list[int] | tuple[int, ...] | np.ndarray) -> np.ndarray:
        self._require_fitted()
        assert self.counts_ is not None
        return self.counts_.copy()


class DecayPopularity(SequenceRecommender):
    """Popularity with exponential time (or position) decay."""

    name = "decaypop"

    def __init__(
        self,
        n_items: int | None = None,
        *,
        half_life_seconds: float = 7 * 24 * 3600.0,
        half_life_events: float = 100.0,
        smoothing: float = 1.0,
    ) -> None:
        if half_life_seconds <= 0.0 or half_life_events <= 0.0:
            raise ModelError("Half-lives must be positive")
        if smoothing < 0.0:
            raise ModelError("smoothing must be non-negative")
        super().__init__(
            n_items=n_items,
            half_life_seconds=float(half_life_seconds),
            half_life_events=float(half_life_events),
            smoothing=float(smoothing),
        )
        self.counts_: np.ndarray | None = None
        self.popularity_: np.ndarray | None = None

    def _fit(self, batch: SequenceBatch) -> None:
        counts = np.full(batch.n_items, float(self.params["smoothing"]), dtype=float)
        use_time = batch.has_timestamps
        for sequence, timestamps in zip(batch.sequences, batch.timestamps, strict=True):
            if use_time:
                age = timestamps.max() - timestamps
                half_life = float(self.params["half_life_seconds"])
            else:
                age = (sequence.size - 1) - np.arange(sequence.size, dtype=np.int64)
                half_life = float(self.params["half_life_events"])
            weights = np.power(0.5, age.astype(float) / half_life)
            np.add.at(counts, sequence, weights)
        total = counts.sum()
        self.counts_ = counts
        self.popularity_ = (
            counts / total if total > 0.0 else np.full(batch.n_items, 1.0 / batch.n_items)
        )

    def predict_scores(self, history: list[int] | tuple[int, ...] | np.ndarray) -> np.ndarray:
        self._require_fitted()
        assert self.counts_ is not None
        return self.counts_.copy()


MostPop = MostPopularity
DecayPop = DecayPopularity


def build_popularity(variant: str = "mostpop", **params: Any) -> SequenceRecommender:
    """Factory used by configs: ``mostpop``/``popularity`` or ``decaypop``."""

    normalized = variant.strip().lower()
    if normalized in {"mostpop", "popularity", "pop"}:
        return MostPopularity(**params)
    if normalized in {"decaypop", "decay"}:
        return DecayPopularity(**params)
    raise ModelError(f"Unknown popularity variant: {variant!r}")
