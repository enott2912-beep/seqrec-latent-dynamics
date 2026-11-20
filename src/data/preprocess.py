"""Preprocessing in the order fixed by the technical specification.

The order is important and is part of the protocol:

1. remove duplicates;
2. filter users and items with too few events (iterated to a stable k-core);
3. limit each user's history to the last ``L`` events;
4. build vocabularies on **train only** and reindex items/users.

All functions are deterministic and idempotent: applying the same
configuration twice produces the same table.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import get_in
from src.common.logging import get_logger
from src.common.paths import resolve_path
from src.data.schema import (
    sort_events,
    validate_events,
)

LOGGER = get_logger("data.preprocess")


class PreprocessError(ValueError):
    """Raised when preprocessing cannot produce a consistent dataset."""


@dataclass(frozen=True)
class PreprocessStats:
    """Counts recorded at each preprocessing step."""

    n_input: int
    n_duplicates_removed: int
    n_after_dedup: int
    n_after_filtering: int
    n_after_length_limit: int
    n_users: int
    n_items: int
    filter_iterations: int
    max_seq_len: int | None

    def as_dict(self) -> dict[str, int | None]:
        return {
            "n_input": self.n_input,
            "n_duplicates_removed": self.n_duplicates_removed,
            "n_after_dedup": self.n_after_dedup,
            "n_after_filtering": self.n_after_filtering,
            "n_after_length_limit": self.n_after_length_limit,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "filter_iterations": self.filter_iterations,
            "max_seq_len": self.max_seq_len,
        }


@dataclass(frozen=True)
class OOVStats:
    """Out-of-vocabulary report for one id column."""

    column: str
    total: int
    known: int
    dropped: int
    oov_ratio: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "total": self.total,
            "known": self.known,
            "dropped": self.dropped,
            "oov_ratio": self.oov_ratio,
        }


@dataclass(frozen=True)
class Vocabulary:
    """A deterministic token -> contiguous index mapping."""

    name: str
    token_to_idx: dict[str, int]
    counts: dict[str, int]
    min_count: int = 1

    def __len__(self) -> int:
        return len(self.token_to_idx)

    @property
    def idx_to_token(self) -> tuple[str, ...]:
        return tuple(
            token for token, _ in sorted(self.token_to_idx.items(), key=lambda pair: pair[1])
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "min_count": self.min_count,
            "token_to_idx": dict(self.token_to_idx),
            "counts": dict(self.counts),
        }

    def save(self, path: str | Path) -> Path:
        destination = resolve_path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(self.as_dict(), handle, ensure_ascii=False, indent=2, sort_keys=True)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        source = resolve_path(path)
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(
            name=str(payload["name"]),
            token_to_idx={str(k): int(v) for k, v in payload["token_to_idx"].items()},
            counts={str(k): int(v) for k, v in payload.get("counts", {}).items()},
            min_count=int(payload.get("min_count", 1)),
        )


def _with_defaults(
    config: Mapping[str, Any] | None,
    *,
    dedup_keys: Iterable[str] | None,
    min_user_events: int | None,
    min_item_events: int | None,
    max_seq_len: int | None,
    filter_max_iterations: int | None,
) -> tuple[list[str], int, int, int | None, int]:
    data_cfg: Mapping[str, Any] = {}
    if config is not None:
        candidate = config.get("data", config)
        if isinstance(candidate, Mapping):
            data_cfg = candidate

    keys = list(
        dedup_keys
        if dedup_keys is not None
        else data_cfg.get("dedup_keys", ["user_id", "item_id", "action_type", "timestamp"])
    )
    user_threshold = int(
        min_user_events if min_user_events is not None else data_cfg.get("min_user_events", 1)
    )
    item_threshold = int(
        min_item_events if min_item_events is not None else data_cfg.get("min_item_events", 1)
    )
    length_value = max_seq_len if max_seq_len is not None else data_cfg.get("max_seq_len", None)
    length = None if length_value in (None, 0) else int(length_value)
    iterations = int(
        filter_max_iterations
        if filter_max_iterations is not None
        else data_cfg.get("filter_max_iterations", 100)
    )

    if not keys:
        raise PreprocessError("dedup_keys must not be empty")
    if user_threshold < 0 or item_threshold < 0:
        raise PreprocessError("Filter thresholds must be non-negative")
    if length is not None and length <= 0:
        raise PreprocessError("max_seq_len must be positive or null/0 for no limit")
    if iterations <= 0:
        raise PreprocessError("filter_max_iterations must be positive")
    return keys, user_threshold, item_threshold, length, iterations


def _filter_k_core(
    frame: pd.DataFrame,
    *,
    min_user_events: int,
    min_item_events: int,
    max_iterations: int,
) -> tuple[pd.DataFrame, int]:
    """Iteratively drop rare users and items until the table is stable.

    A threshold is evaluated on the current table, so dropping items can make
    a user rare and vice versa. Iteration guarantees that the result is a true
    k-core and that a second call to ``preprocess_events`` changes nothing.
    """

    current = frame
    for iteration in range(1, max_iterations + 1):
        if current.empty:
            return current, iteration

        user_counts = current.groupby("user_id", observed=True)["item_id"].transform("size")
        item_counts = current.groupby("item_id", observed=True)["item_id"].transform("size")
        mask = (user_counts >= min_user_events) & (item_counts >= min_item_events)
        if bool(mask.all()):
            return current, iteration
        current = current.loc[mask]

    if current.empty:
        return current, max_iterations
    user_counts = current.groupby("user_id", observed=True)["item_id"].transform("size")
    item_counts = current.groupby("item_id", observed=True)["item_id"].transform("size")
    if not bool(((user_counts >= min_user_events) & (item_counts >= min_item_events)).all()):
        raise PreprocessError(
            "Rare-user/rare-item filtering did not converge in "
            f"{max_iterations} iterations; increase data.filter_max_iterations"
        )
    return current, max_iterations


def preprocess_events(
    events: pd.DataFrame,
    config: Mapping[str, Any] | None = None,
    *,
    dedup_keys: Iterable[str] | None = None,
    min_user_events: int | None = None,
    min_item_events: int | None = None,
    max_seq_len: int | None = None,
    filter_max_iterations: int | None = None,
) -> tuple[pd.DataFrame, PreprocessStats]:
    """Run duplicate removal, rare-entity filtering and length limiting.

    Reindexing is deliberately **not** done here: it needs the train split.
    See :func:`fit_item_vocabulary` and :func:`apply_vocabulary`.
    """

    keys, user_threshold, item_threshold, length, iterations = _with_defaults(
        config,
        dedup_keys=dedup_keys,
        min_user_events=min_user_events,
        min_item_events=min_item_events,
        max_seq_len=max_seq_len,
        filter_max_iterations=filter_max_iterations,
    )

    frame = validate_events(events)
    n_input = len(frame)
    frame = sort_events(frame)

    missing_keys = [column for column in keys if column not in frame.columns]
    if missing_keys:
        raise PreprocessError("Deduplication columns are missing: " + ", ".join(missing_keys))
    frame = frame.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)
    n_after_dedup = len(frame)

    frame, filter_iterations = _filter_k_core(
        frame,
        min_user_events=user_threshold,
        min_item_events=item_threshold,
        max_iterations=iterations,
    )
    frame = frame.reset_index(drop=True)
    n_after_filtering = len(frame)

    if length is not None and not frame.empty:
        frame = (
            frame.groupby("user_id", group_keys=False, observed=True)
            .tail(length)
            .reset_index(drop=True)
        )
    n_after_length = len(frame)

    frame = sort_events(frame)
    frame = validate_events(frame, require_sorted=True, allow_empty=True)

    stats = PreprocessStats(
        n_input=n_input,
        n_duplicates_removed=n_input - n_after_dedup,
        n_after_dedup=n_after_dedup,
        n_after_filtering=n_after_filtering,
        n_after_length_limit=n_after_length,
        n_users=int(frame["user_id"].nunique()),
        n_items=int(frame["item_id"].nunique()),
        filter_iterations=filter_iterations,
        max_seq_len=length,
    )
    LOGGER.info(
        "Preprocessed events: %d -> %d (duplicates=%d, filter=%d, length=%d), "
        "users=%d, items=%d, iterations=%d",
        stats.n_input,
        stats.n_after_length_limit,
        stats.n_duplicates_removed,
        stats.n_after_filtering,
        stats.n_after_length_limit,
        stats.n_users,
        stats.n_items,
        stats.filter_iterations,
    )
    return frame, stats


def _assert_train_only(events: pd.DataFrame, *, allow_unsplit: bool = True) -> None:
    if "split" not in events.columns:
        if not allow_unsplit:
            raise PreprocessError("A 'split' column is required to build train vocabularies")
        return
    assigned = events["split"].dropna()
    if assigned.empty:
        return
    non_train = assigned[assigned != "train"]
    if not non_train.empty:
        raise PreprocessError(
            "Vocabularies and statistics may only be built on train events; "
            f"found {len(non_train)} non-train rows"
        )


def fit_vocabulary(
    events: pd.DataFrame,
    *,
    column: str,
    name: str,
    min_count: int = 1,
) -> Vocabulary:
    """Build a deterministic vocabulary for *column*.

    Tokens are ordered by descending frequency, then lexicographically. With a
    tie, this is stable across runs and platforms.
    """

    if min_count <= 0:
        raise PreprocessError("min_count must be positive")
    if column not in events.columns:
        raise PreprocessError(f"Column {column!r} is missing")

    counts = (
        events[column]
        .dropna()
        .astype("string")
        .value_counts()
        .rename_axis("token")
        .reset_index(name="count")
    )
    counts = counts[counts["count"] >= min_count]
    counts = counts.sort_values(
        ["count", "token"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)

    token_to_idx = {str(token): index for index, token in enumerate(counts["token"].tolist())}
    count_map = {
        str(token): int(count)
        for token, count in zip(counts["token"], counts["count"], strict=True)
    }
    LOGGER.debug(
        "Fitted vocabulary %s for %s: %d tokens (min_count=%d)",
        name,
        column,
        len(token_to_idx),
        min_count,
    )
    return Vocabulary(
        name=name,
        token_to_idx=token_to_idx,
        counts=count_map,
        min_count=min_count,
    )


def fit_item_vocabulary(
    train_events: pd.DataFrame,
    config: Mapping[str, Any] | None = None,
    *,
    min_count: int | None = None,
) -> Vocabulary:
    """Fit the item vocabulary on train events only."""

    _assert_train_only(train_events)
    if min_count is None:
        min_count = int(get_in(config, "data.min_item_count", 1) if config else 1)
    return fit_vocabulary(
        train_events,
        column="item_id",
        name="item",
        min_count=int(min_count),
    )


def fit_user_vocabulary(train_events: pd.DataFrame) -> Vocabulary:
    """Fit the user vocabulary on train events only."""

    _assert_train_only(train_events)
    return fit_vocabulary(train_events, column="user_id", name="user", min_count=1)


def apply_vocabulary(
    events: pd.DataFrame,
    vocabulary: Vocabulary,
    *,
    source_column: str,
    index_column: str,
    drop_unknown: bool = True,
) -> tuple[pd.DataFrame, OOVStats]:
    """Map raw ids to indices, optionally dropping unknown values.

    When ``drop_unknown`` is false, unknown ids receive the sentinel index
    ``-1`` so they remain auditable. When true they are removed and the OOV
    ratio is reported for logging.
    """

    if source_column not in events.columns:
        raise PreprocessError(f"Column {source_column!r} is missing")
    frame = events.copy()
    mapped = frame[source_column].map(vocabulary.token_to_idx)
    unknown_mask = mapped.isna()
    total = len(frame)
    unknown = int(unknown_mask.sum())

    if drop_unknown:
        frame = frame.loc[~unknown_mask].copy()
        mapped = mapped.loc[~unknown_mask]
        dropped = unknown
    else:
        frame = frame.copy()
        mapped = mapped.fillna(-1)
        dropped = 0

    frame[index_column] = mapped.astype("int64")
    stats = OOVStats(
        column=source_column,
        total=total,
        known=total - unknown,
        dropped=dropped,
        oov_ratio=(unknown / total) if total else 0.0,
    )
    if unknown:
        LOGGER.info(
            "OOV %s: %d/%d (%.3f%%), dropped=%d",
            source_column,
            unknown,
            total,
            100.0 * stats.oov_ratio,
            dropped,
        )
    return frame, stats


def apply_item_vocabulary(
    events: pd.DataFrame,
    vocabulary: Vocabulary,
    config: Mapping[str, Any] | None = None,
    *,
    drop_oov: bool | None = None,
) -> tuple[pd.DataFrame, OOVStats]:
    if drop_oov is None:
        drop_oov = bool(get_in(config, "data.drop_oov", True) if config else True)
    return apply_vocabulary(
        events,
        vocabulary,
        source_column="item_id",
        index_column="item_idx",
        drop_unknown=drop_oov,
    )


def apply_user_vocabulary(
    events: pd.DataFrame,
    vocabulary: Vocabulary,
    config: Mapping[str, Any] | None = None,
    *,
    drop_unknown: bool | None = None,
) -> tuple[pd.DataFrame, OOVStats]:
    if drop_unknown is None:
        drop_unknown = bool(get_in(config, "data.drop_unknown_users", True) if config else True)
    return apply_vocabulary(
        events,
        vocabulary,
        source_column="user_id",
        index_column="user_idx",
        drop_unknown=drop_unknown,
    )


def reindex_splits(
    events: pd.DataFrame,
    train_events: pd.DataFrame,
    config: Mapping[str, Any] | None = None,
    *,
    item_vocabulary: Vocabulary | None = None,
    user_vocabulary: Vocabulary | None = None,
) -> tuple[pd.DataFrame, dict[str, OOVStats], Vocabulary, Vocabulary]:
    """Fit train vocabularies and attach ``item_idx``/``user_idx`` to all rows.

    This is the last preprocessing step. Unknown items/users in val/test are
    dropped by default; train events are guaranteed to be covered by the
    vocabularies (except items below ``data.min_item_count``).
    """

    if item_vocabulary is None:
        item_vocabulary = fit_item_vocabulary(train_events, config)
    if user_vocabulary is None:
        user_vocabulary = fit_user_vocabulary(train_events)

    frame, item_stats = apply_item_vocabulary(events, item_vocabulary, config)
    frame, user_stats = apply_user_vocabulary(frame, user_vocabulary, config)
    if not frame.empty:
        frame = validate_events(frame, allow_empty=True)
    return frame, {"item": item_stats, "user": user_stats}, item_vocabulary, user_vocabulary
