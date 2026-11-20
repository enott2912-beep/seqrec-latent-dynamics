"""Global temporal split (GTS) with an explicit gap between train and val.

Timestamps are inclusive::

    train: timestamp <= t_train_end
    gap:   t_train_end < timestamp <= t_train_end + gap
    val:   t_train_end + gap < timestamp <= t_val_end
    test:  timestamp > t_val_end

The gap rows are kept in the table with ``split == "gap"`` so that no event is
lost and every split can be audited. Statistics, vocabularies and model
parameters are computed on train only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.common.logging import get_logger
from src.data.schema import (
    SPLITS,
    SchemaError,
    compute_statistics,
    sort_events,
    validate_events,
)

LOGGER = get_logger("data.splits")


class SplitError(ValueError):
    """Raised when split boundaries are invalid or leak future events."""


@dataclass(frozen=True)
class SplitSummary:
    """Per-split counts and time ranges."""

    split: str
    n_events: int
    n_users: int
    n_items: int
    min_timestamp: int | None
    max_timestamp: int | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "n_events": self.n_events,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "min_timestamp": self.min_timestamp,
            "max_timestamp": self.max_timestamp,
        }


def _resolve_boundaries(
    config: Mapping[str, Any] | None,
    t_train_end: int | None,
    gap: int | None,
    t_val_end: int | None,
) -> tuple[int, int, int]:
    if config is not None:
        start = config.get("split", config)
        if isinstance(start, Mapping):
            if t_train_end is None:
                t_train_end = start.get("t_train_end")
            if t_val_end is None:
                t_val_end = start.get("t_val_end")
            if gap is None:
                gap = start.get("gap_seconds", 0)

    if t_train_end is None or t_val_end is None:
        raise SplitError(
            "t_train_end and t_val_end are required (pass them explicitly or set "
            "split.t_train_end/split.t_val_end in the config)"
        )
    gap_value = 0 if gap is None else int(gap)
    train_end = int(t_train_end)
    val_end = int(t_val_end)
    if gap_value < 0:
        raise SplitError("gap must be non-negative seconds")
    if train_end < 0 or val_end < 0:
        raise SplitError("Boundary timestamps must be non-negative Unix seconds")
    if train_end >= val_end:
        raise SplitError("t_train_end must be strictly earlier than t_val_end")
    return train_end, gap_value, val_end


def assign_splits(
    events: pd.DataFrame,
    t_train_end: int,
    gap: int,
    t_val_end: int,
) -> pd.DataFrame:
    """Assign ``train``/``gap``/``val``/``test`` labels and sort the events."""

    frame = sort_events(validate_events(events))
    train_end = int(t_train_end)
    gap_end = train_end + int(gap)
    val_end = int(t_val_end)

    timestamps = frame["timestamp"]
    frame["split"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    frame.loc[timestamps <= train_end, "split"] = "train"
    if gap_end > train_end:
        mask = (timestamps > train_end) & (timestamps <= gap_end)
        frame.loc[mask, "split"] = "gap"
    mask = (timestamps > gap_end) & (timestamps <= val_end)
    frame.loc[mask, "split"] = "val"
    frame.loc[timestamps > val_end, "split"] = "test"

    if frame["split"].isna().any():  # pragma: no cover - defensive
        raise SplitError("Internal error: some events were not assigned to a split")
    return frame


def global_temporal_split(
    events: pd.DataFrame,
    t_train_end: int | None = None,
    gap: int | None = None,
    t_val_end: int | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    require_nonempty: bool = True,
) -> pd.DataFrame:
    """Apply the global temporal split and verify the leakage invariants.

    ``config`` can supply missing boundaries from ``split.*``. The resulting
    frame is sorted by user/time and carries a non-null ``split`` column.
    """

    train_end, gap_value, val_end = _resolve_boundaries(config, t_train_end, gap, t_val_end)
    frame = assign_splits(events, train_end, gap_value, val_end)
    assert_no_time_leakage(frame, gap=gap_value, require_nonempty=require_nonempty)

    summary = split_summary(frame)
    LOGGER.info(
        "GTS assigned: train=%d, gap=%d, val=%d, test=%d (train_end=%d, " "gap=%ds, val_end=%d)",
        *(summary[name]["n_events"] for name in SPLITS),
        train_end,
        gap_value,
        val_end,
    )
    return frame


def _bounds(frame: pd.DataFrame, split: str) -> tuple[int | None, int | None]:
    selected = frame.loc[frame["split"] == split, "timestamp"]
    if selected.empty:
        return None, None
    return int(selected.min()), int(selected.max())


def assert_no_time_leakage(
    events: pd.DataFrame,
    *,
    gap: int = 0,
    require_nonempty: bool = True,
) -> None:
    """Verify ``max(train)+gap < min(val)`` and ``max(val) < min(test)``.

    The check is global: it also guarantees that no gap row appears inside
    train/val and that gap rows sit strictly between the two splits.
    """

    if "split" not in events.columns:
        raise SplitError("Column 'split' is required to check leakage")
    if events["split"].isna().any():
        raise SplitError("Every event must have an assigned split")
    unknown = set(events["split"].dropna().unique()) - set(SPLITS)
    if unknown:
        raise SplitError("Unknown split labels: " + ", ".join(sorted(unknown)))
    if int(gap) < 0:
        raise SplitError("gap must be non-negative seconds")

    bounds = {name: _bounds(events, name) for name in SPLITS}
    if require_nonempty:
        empty = [name for name, (low, high) in bounds.items() if low is None and name != "gap"]
        if empty:
            raise SplitError("Empty required split(s): " + ", ".join(empty))

    _train_min, train_max = bounds["train"]
    gap_min, gap_max = bounds["gap"]
    val_min, val_max = bounds["val"]
    test_min, _test_max = bounds["test"]

    if train_max is not None and val_min is not None and train_max + int(gap) >= val_min:
        raise SplitError(
            "Time leakage: max(train)+gap must be strictly before min(val) "
            f"({train_max}+{gap} >= {val_min})"
        )
    if train_max is not None and gap_min is not None and train_max >= gap_min:
        raise SplitError("Time leakage: gap events appear before/at the train end")
    if gap_max is not None and val_min is not None and gap_max >= val_min:
        raise SplitError("Time leakage: gap rows overlap validation")
    if val_max is not None and test_min is not None and val_max >= test_min:
        raise SplitError(
            f"Time leakage: max(val) must be strictly before min(test) ({val_max} >= {test_min})"
        )
    if train_max is not None and test_min is not None and train_max >= test_min:
        raise SplitError("Time leakage: train events appear after test events")


def split_summary(events: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Return a JSON-friendly summary for every split label."""

    if "split" not in events.columns:
        raise SplitError("Column 'split' is required for a split summary")
    summaries: dict[str, dict[str, Any]] = {}
    for name in SPLITS:
        selected = events.loc[events["split"] == name]
        low, high = _bounds(events, name)
        summaries[name] = SplitSummary(
            split=name,
            n_events=len(selected),
            n_users=int(selected["user_id"].nunique()) if not selected.empty else 0,
            n_items=int(selected["item_id"].nunique()) if not selected.empty else 0,
            min_timestamp=low,
            max_timestamp=high,
        ).as_dict()
    return summaries


def train_events(events: pd.DataFrame) -> pd.DataFrame:
    """Return the train slice, failing if no split labels are present."""

    if "split" not in events.columns:
        raise SplitError("Column 'split' is required to select train events")
    return events.loc[events["split"] == "train"].reset_index(drop=True)


def train_statistics(events: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics on train events only."""

    return compute_statistics(train_events(events))


def split_boundaries_from_quantiles(
    events: pd.DataFrame,
    *,
    train_quantile: float = 0.6,
    val_quantile: float = 0.8,
    gap: int = 0,
) -> tuple[int, int]:
    """Derive integer boundaries for exploratory runs.

    This helper is not part of the evaluation protocol; experiment configs
    must set explicit timestamps. It is used by the stage-1 smoke run and can
    be used when exploring a new dataset.
    """

    if not 0.0 < train_quantile < val_quantile < 1.0:
        raise SplitError("Require 0 < train_quantile < val_quantile < 1")
    timestamps = np.sort(validate_events(events)["timestamp"].to_numpy(dtype="int64"))
    train_end = int(np.floor(np.quantile(timestamps, train_quantile)))
    val_end = int(np.floor(np.quantile(timestamps, val_quantile)))

    # Move the boundary to actual timestamps so that both splits are nonempty.
    unique = np.unique(timestamps)
    train_candidates = unique[unique <= train_end]
    val_candidates = unique[unique > train_end + int(gap)]
    if train_candidates.size == 0 or val_candidates.size == 0:
        raise SplitError("Cannot derive non-empty train/val boundaries from these events")
    train_end = int(train_candidates[-1])
    if val_end <= train_end + int(gap):
        later = unique[unique > train_end + int(gap)]
        if later.size == 0:
            raise SplitError("No timestamps remain for validation/test")
        val_end = int(later[min(len(later) - 1, max(0, len(later) // 2))])
    if val_end <= train_end + int(gap):
        raise SplitError("Derived validation boundary does not leave room for a gap")
    if not (unique > val_end).any():
        raise SplitError("No timestamps remain for the test split")
    return train_end, val_end


def check_split_statistics_independent(
    all_events: pd.DataFrame,
    baseline: Mapping[str, Any],
) -> None:
    """Assert that train statistics do not depend on val/test rows.

    This is a test-oriented helper: it recomputes statistics from the train
    slice of *all_events* and compares them with *baseline*. It is used to
    document that adding/removing future events cannot change train stats.
    """

    current = train_statistics(all_events)
    if current != dict(baseline):
        differing = {
            key: (baseline.get(key), current.get(key))
            for key in set(baseline) | set(current)
            if baseline.get(key) != current.get(key)
        }
        raise SchemaError(f"Train statistics changed with future data: {differing}")
