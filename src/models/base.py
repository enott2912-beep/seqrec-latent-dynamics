"""Common interface for classical and neural sequential recommenders.

Every model implements::

    model.fit(train)
    scores = model.predict_scores(history)   # full catalog, length n_items
    state = model.predict_state(history)     # HMM only
    params = model.get_params()

``train`` is either a canonical event table with ``item_idx`` (and optionally
``user_idx``/``timestamp``) or an explicit sequence of item-index sequences.
The interface is intentionally minimal so that stage-5 neural models can use
the same evaluation code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from typing_extensions import Self


class ModelError(ValueError):
    """Raised for invalid training data, histories or model settings."""


@dataclass(frozen=True)
class SequenceBatch:
    """Item-index sequences, aligned timestamps and the catalog size."""

    sequences: tuple[np.ndarray, ...]
    timestamps: tuple[np.ndarray, ...]
    n_items: int
    has_timestamps: bool

    @property
    def n_sequences(self) -> int:
        return len(self.sequences)

    @property
    def n_events(self) -> int:
        return int(sum(sequence.size for sequence in self.sequences))

    def all_items(self) -> np.ndarray:
        if not self.sequences:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(self.sequences)


def _as_item_array(values: Any, *, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        array = array.ravel()
    try:
        indices = array.astype(np.int64)
    except (TypeError, ValueError) as exc:
        raise ModelError(f"{name} must contain integer item indices") from exc
    return indices[indices >= 0]


def _batch_from_frame(
    frame: pd.DataFrame,
    *,
    n_items: int | None,
    user_column: str,
    item_column: str,
    time_column: str,
) -> SequenceBatch:
    item_key = item_column if item_column in frame.columns else "item_idx"
    if item_key not in frame.columns:
        raise ModelError("Training events must contain 'item_idx'")
    user_key = user_column if user_column in frame.columns else None
    time_key = time_column if time_column in frame.columns else None

    working = frame.copy()
    sort_keys = [key for key in (user_key, time_key) if key is not None]
    if sort_keys:
        working = working.sort_values(sort_keys, kind="stable")

    groups = working.groupby(user_key, sort=False) if user_key else [(None, working)]
    sequences: list[np.ndarray] = []
    timestamps: list[np.ndarray] = []
    for _, group in groups:
        items = _as_item_array(group[item_key].to_numpy(), name=item_key)
        if items.size == 0:
            continue
        sequences.append(items)
        if time_key is not None:
            times = np.asarray(group[time_key].to_numpy(), dtype=np.int64)
            times = times[np.asarray(group[item_key].to_numpy()).astype(np.int64) >= 0]
            timestamps.append(times)
        else:
            timestamps.append(np.arange(items.size, dtype=np.int64))
    if not sequences:
        raise ModelError("Training data contains no valid events")

    observed_max = int(max(sequence.max() for sequence in sequences))
    effective_n_items = observed_max + 1 if n_items is None else int(n_items)
    if effective_n_items <= observed_max:
        raise ModelError(f"n_items={effective_n_items} does not cover observed item {observed_max}")
    return SequenceBatch(
        sequences=tuple(sequences),
        timestamps=tuple(timestamps),
        n_items=effective_n_items,
        has_timestamps=time_key is not None,
    )


def to_sequence_batch(
    train: pd.DataFrame | Sequence[Sequence[int]],
    *,
    n_items: int | None = None,
    user_column: str = "user_idx",
    item_column: str = "item_idx",
    time_column: str = "timestamp",
) -> SequenceBatch:
    """Normalize supported training inputs into a :class:`SequenceBatch`."""

    if isinstance(train, pd.DataFrame):
        return _batch_from_frame(
            train,
            n_items=n_items,
            user_column=user_column,
            item_column=item_column,
            time_column=time_column,
        )

    sequences: list[np.ndarray] = []
    for sequence in train:
        items = _as_item_array(sequence, name="sequence")
        if items.size:
            sequences.append(items)
    if not sequences:
        raise ModelError("Training data contains no valid events")
    observed_max = int(max(sequence.max() for sequence in sequences))
    effective_n_items = observed_max + 1 if n_items is None else int(n_items)
    if effective_n_items <= observed_max:
        raise ModelError(f"n_items={effective_n_items} does not cover observed item {observed_max}")
    return SequenceBatch(
        sequences=tuple(sequences),
        timestamps=tuple(np.arange(sequence.size, dtype=np.int64) for sequence in sequences),
        n_items=effective_n_items,
        has_timestamps=False,
    )


class SequenceRecommender(ABC):
    """Base class with fit/predict/get_params conventions."""

    name: str = "base"

    def __init__(self, n_items: int | None = None, **params: Any) -> None:
        if n_items is not None and int(n_items) <= 0:
            raise ModelError("n_items must be positive")
        self.requested_n_items = None if n_items is None else int(n_items)
        self.params: dict[str, Any] = dict(params)
        self.n_items_: int | None = None
        self.batch_: SequenceBatch | None = None
        self.is_fitted = False

    def fit(
        self,
        train: pd.DataFrame | Sequence[Sequence[int]],
        *,
        n_items: int | None = None,
    ) -> Self:
        requested = self.requested_n_items if n_items is None else int(n_items)
        batch = to_sequence_batch(train, n_items=requested)
        self.n_items_ = batch.n_items
        self.batch_ = batch
        self._fit(batch)
        self.is_fitted = True
        return self

    @abstractmethod
    def _fit(self, batch: SequenceBatch) -> None:
        """Estimate model parameters from a normalized batch."""

    @abstractmethod
    def predict_scores(self, history: Sequence[int]) -> np.ndarray:
        """Return scores for all ``n_items`` catalog items."""

    def predict_state(self, history: Sequence[int]) -> int:
        raise NotImplementedError(f"{type(self).__name__} has no discrete state")

    @property
    def n_items(self) -> int:
        self._require_fitted()
        assert self.n_items_ is not None
        return self.n_items_

    def _require_fitted(self) -> None:
        if not self.is_fitted or self.n_items_ is None:
            raise ModelError(f"{type(self).__name__} is not fitted")

    def history_array(self, history: Sequence[int]) -> np.ndarray:
        self._require_fitted()
        assert self.n_items_ is not None
        array = np.asarray(history, dtype=np.int64).ravel()
        return array[(array >= 0) & (array < self.n_items_)]

    def get_params(self) -> dict[str, Any]:
        return {"name": self.name, "n_items": self.requested_n_items, **self.params}


def popularity_from_batch(
    batch: SequenceBatch, *, smoothing: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw counts and normalized popularity for a batch."""

    if smoothing < 0.0:
        raise ModelError("smoothing must be non-negative")
    counts = np.full(batch.n_items, float(smoothing), dtype=float)
    items = batch.all_items()
    if items.size:
        np.add.at(counts, items, 1.0)
    total = counts.sum()
    if total <= 0.0:
        popularity = np.full(batch.n_items, 1.0 / batch.n_items, dtype=float)
    else:
        popularity = counts / total
    return counts, popularity
