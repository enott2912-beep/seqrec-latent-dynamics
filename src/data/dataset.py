"""History -> target example construction with strict causal slicing.

An example is a tuple of the user's last ``L`` known items before a target
event and the target item. History is always taken from rows that precede the
target **inside the same user's sorted sequence**; target events from a future
split can never enter history.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import get_in
from src.common.logging import get_logger
from src.data.schema import SchemaError, sort_events, validate_events

LOGGER = get_logger("data.dataset")


class DatasetError(ValueError):
    """Raised when examples cannot be built under the requested protocol."""


@dataclass(frozen=True)
class NextItemExample:
    """One next-item prediction example."""

    user_idx: int
    target_item_idx: int
    target_timestamp: int
    target_position: int
    target_split: str
    history_item_idx: tuple[int, ...]
    history_end_timestamp: int | None
    history_timestamps: tuple[int, ...] = ()
    history_actions: tuple[str, ...] = ()

    @property
    def history_length(self) -> int:
        return len(self.history_item_idx)

    def as_dict(self) -> dict[str, Any]:
        return {
            "user_idx": self.user_idx,
            "target_item_idx": self.target_item_idx,
            "target_timestamp": self.target_timestamp,
            "target_position": self.target_position,
            "target_split": self.target_split,
            "history_item_idx": list(self.history_item_idx),
            "history_length": self.history_length,
            "history_end_timestamp": self.history_end_timestamp,
        }


def _as_set(value: str | Iterable[str]) -> frozenset[str]:
    values = {value} if isinstance(value, str) else set(value)
    if not values:
        raise DatasetError("At least one split must be provided")
    return frozenset(values)


def _resolve_settings(
    config: Mapping[str, Any] | None,
    *,
    max_history_len: int | None,
    min_history_len: int | None,
    targets: str | None,
) -> tuple[int, int, str]:
    max_len = (
        int(max_history_len)
        if max_history_len is not None
        else int(get_in(config, "dataset.max_history_len", 50) if config else 50)
    )
    min_len = (
        int(min_history_len)
        if min_history_len is not None
        else int(get_in(config, "dataset.min_history_len", 1) if config else 1)
    )
    target_mode = (
        targets
        if targets is not None
        else str(get_in(config, "dataset.eval_targets", "last") if config else "last")
    )
    if max_len <= 0:
        raise DatasetError("max_history_len must be positive")
    if min_len < 0:
        raise DatasetError("min_history_len must be non-negative")
    if min_len > max_len:
        raise DatasetError("min_history_len cannot exceed max_history_len")
    if target_mode not in {"all", "last"}:
        raise DatasetError("targets must be 'all' or 'last'")
    return max_len, min_len, target_mode


def _prepare(events: pd.DataFrame) -> pd.DataFrame:
    missing = [
        column
        for column in ("user_idx", "item_idx", "timestamp", "split")
        if column not in events.columns
    ]
    if missing:
        raise DatasetError(
            "Examples require reindexed events with split labels; missing: " + ", ".join(missing)
        )
    frame = sort_events(validate_events(events))
    if bool((frame["user_idx"] < 0).any()):
        raise DatasetError("Negative user_idx values are not allowed in examples")
    if frame["split"].isna().any():
        raise DatasetError("Every event must have an assigned split")
    return frame


def make_next_item_examples(
    events: pd.DataFrame,
    *,
    target_split: str | Iterable[str],
    history_splits: str | Iterable[str],
    max_history_len: int = 50,
    min_history_len: int = 1,
    targets: str = "all",
    include_history_features: bool = False,
) -> list[NextItemExample]:
    """Build examples for events in *target_split*.

    ``history_splits`` controls which earlier events may be used as history.
    For evaluation on test, pass ``("train", "gap", "val")``. For training on
    train, pass ``("train",)``; earlier train events then form the prefix.

    ``targets="all"`` returns one example per eligible target event,
    ``targets="last"`` returns only the last target event per user.
    """

    max_len, min_len, _ = _resolve_settings(
        None,
        max_history_len=max_history_len,
        min_history_len=min_history_len,
        targets=targets,
    )
    target_set = _as_set(target_split)
    history_set = _as_set(history_splits)
    frame = _prepare(events)

    examples: list[NextItemExample] = []
    for user_idx, group in frame.groupby("user_idx", sort=True, observed=True):
        if int(user_idx) < 0:
            continue
        item_idx = group["item_idx"].to_numpy(dtype="int64", copy=False)
        split = group["split"].to_numpy(dtype=object, copy=False)
        timestamps = group["timestamp"].to_numpy(dtype="int64", copy=False)
        actions = group["action_type"].to_numpy() if include_history_features else None
        in_history = np.isin(split, list(history_set))
        is_target = np.isin(split, list(target_set))
        positions = np.flatnonzero(is_target)
        if targets == "last":
            positions = positions[-1:] if positions.size else positions

        for position in positions.tolist():
            target_item = int(item_idx[position])
            if target_item < 0:
                continue
            history_positions = np.flatnonzero(in_history[:position])
            history_positions = history_positions[item_idx[history_positions] >= 0]
            if history_positions.size > max_len:
                history_positions = history_positions[-max_len:]
            if history_positions.size < min_len:
                continue
            history = item_idx[history_positions]
            examples.append(
                NextItemExample(
                    user_idx=int(user_idx),
                    target_item_idx=target_item,
                    target_timestamp=int(timestamps[position]),
                    target_position=int(position),
                    target_split=str(split[position]),
                    history_item_idx=tuple(int(value) for value in history.tolist()),
                    history_end_timestamp=int(timestamps[history_positions[-1]]),
                    history_timestamps=(
                        tuple(timestamps[history_positions].tolist())
                        if include_history_features else ()
                    ),
                    history_actions=(
                        tuple(actions[history_positions].tolist()) if actions is not None else ()
                    ),
                )
            )

    examples.sort(
        key=lambda example: (
            example.target_timestamp,
            example.user_idx,
            example.target_position,
        )
    )
    LOGGER.info(
        "Built %d next-item examples (target=%s, history=%s, L=%d, targets=%s)",
        len(examples),
        sorted(target_set),
        sorted(history_set),
        max_len,
        targets,
    )
    return examples


def make_training_examples(
    events: pd.DataFrame,
    config: Mapping[str, Any] | None = None,
    *,
    max_history_len: int | None = None,
    min_history_len: int | None = None,
    targets: str = "all",
) -> list[NextItemExample]:
    """Prefix examples from train events for next-item training."""

    max_len, min_len, _ = _resolve_settings(
        config,
        max_history_len=max_history_len,
        min_history_len=min_history_len,
        targets=targets,
    )
    return make_next_item_examples(
        events,
        target_split="train",
        history_splits=("train",),
        max_history_len=max_len,
        min_history_len=min_len,
        targets=targets,
    )


def make_evaluation_examples(
    events: pd.DataFrame,
    config: Mapping[str, Any] | None = None,
    *,
    target_split: str = "test",
    history_splits: Sequence[str] = ("train", "gap", "val"),
    max_history_len: int | None = None,
    min_history_len: int | None = None,
    targets: str | None = None,
    include_history_features: bool = False,
) -> list[NextItemExample]:
    """Examples for the final evaluation protocol (test target by default)."""

    max_len, min_len, target_mode = _resolve_settings(
        config,
        max_history_len=max_history_len,
        min_history_len=min_history_len,
        targets=targets,
    )
    return make_next_item_examples(
        events,
        target_split=target_split,
        history_splits=history_splits,
        max_history_len=max_len,
        min_history_len=min_len,
        targets=target_mode,
        include_history_features=include_history_features,
    )


def examples_to_frame(examples: Sequence[NextItemExample]) -> pd.DataFrame:
    """Convert examples to a tabular form (useful for debugging/exports)."""

    return pd.DataFrame(
        [
            {
                "user_idx": example.user_idx,
                "target_item_idx": example.target_item_idx,
                "target_timestamp": example.target_timestamp,
                "target_position": example.target_position,
                "target_split": example.target_split,
                "history_length": example.history_length,
                "history_item_idx": list(example.history_item_idx),
                "history_end_timestamp": example.history_end_timestamp,
            }
            for example in examples
        ]
    )


def assert_no_future_in_history(examples: Sequence[NextItemExample]) -> None:
    """Verify that no history event is later than its target event."""

    for example in examples:
        if example.history_end_timestamp is None:
            continue
        if example.history_end_timestamp > example.target_timestamp:
            raise SchemaError(
                "History contains a future event: "
                f"user={example.user_idx}, history_end={example.history_end_timestamp}, "
                f"target={example.target_timestamp}"
            )
