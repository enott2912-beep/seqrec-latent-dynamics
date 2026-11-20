"""Canonical event schema, coercion and validation.

Canonical event columns
-----------------------
``user_id`` : str
    Anonymized or raw user identifier (always stored as a string).
``item_id`` : str
    Raw item identifier. After vocabulary fitting ``item_idx`` is added.
``action_type`` : str
    Event/action type (click, play, purchase, ...).
``timestamp`` : int64
    Unix UTC timestamp in seconds.
``is_organic`` : boolean (optional)
    ``False`` means the event was initiated by the recommender.
``session_id`` : string (optional)
    Session identifier; can be recomputed from pauses.
``split`` : str (optional)
    One of ``train``, ``gap``, ``val``, ``test``.
``item_idx`` / ``user_idx`` : int64 (derived)
    Contiguous indices built on train only.

The schema deliberately keeps raw ids next to indices: raw ids are needed for
auditing and for joining ground truth, indices for models.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("user_id", "item_id", "action_type", "timestamp")
OPTIONAL_COLUMNS = ("is_organic", "session_id", "split")
DERIVED_COLUMNS = ("user_idx", "item_idx")
SPLITS = ("train", "gap", "val", "test")
SPLIT_ORDER = {name: position for position, name in enumerate(SPLITS)}

_TRUE_VALUES = {"1", "true", "t", "yes", "y", "organic"}
_FALSE_VALUES = {"0", "false", "f", "no", "n", "non-organic", "inorganic"}


class SchemaError(ValueError):
    """Raised when an event table violates the canonical schema."""


def empty_events() -> pd.DataFrame:
    """Return an empty canonical table with the expected dtypes."""

    frame = pd.DataFrame(
        {
            "user_id": pd.Series(dtype="string"),
            "item_id": pd.Series(dtype="string"),
            "action_type": pd.Series(dtype="string"),
            "timestamp": pd.Series(dtype="int64"),
            "is_organic": pd.Series(dtype="boolean"),
            "session_id": pd.Series(dtype="string"),
            "split": pd.Series(dtype="string"),
        }
    )
    return frame


def _as_frame(events: pd.DataFrame | Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    if isinstance(events, pd.DataFrame):
        return events.copy(deep=True)
    try:
        return pd.DataFrame(list(events))
    except TypeError as exc:
        raise SchemaError("Events must be a DataFrame or an iterable of mappings") from exc


def _require_columns(frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise SchemaError(
            "Missing required event columns: "
            + ", ".join(missing)
            + f"; expected {REQUIRED_COLUMNS}"
        )


def _clean_strings(series: pd.Series, *, name: str) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    if cleaned.isna().any():
        raise SchemaError(f"Column {name!r} contains null identifiers")
    if (cleaned == "").any():
        raise SchemaError(f"Column {name!r} contains empty identifiers")
    return cleaned


def _clean_optional_string(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    return cleaned.mask(cleaned == "")


def _coerce_bool(series: pd.Series) -> pd.Series:
    def convert(value: Any) -> Any:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return pd.NA
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)) and value in (0, 1):
            return bool(value)
        text = str(value).strip().lower()
        if text in _TRUE_VALUES:
            return True
        if text in _FALSE_VALUES:
            return False
        raise SchemaError(f"Cannot interpret {value!r} as a boolean flag")

    return series.map(convert).astype("boolean")


def coerce_events(events: pd.DataFrame | Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Coerce raw columns to canonical dtypes.

    The function is intentionally strict: it fails loudly on missing/blank ids
    and non-integer timestamps instead of silently repairing data.
    """

    frame = _as_frame(events)
    _require_columns(frame)

    frame["user_id"] = _clean_strings(frame["user_id"], name="user_id")
    frame["item_id"] = _clean_strings(frame["item_id"], name="item_id")
    frame["action_type"] = _clean_strings(frame["action_type"], name="action_type")

    timestamps = pd.to_numeric(frame["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise SchemaError("Column 'timestamp' contains non-numeric values")
    values = timestamps.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise SchemaError("Column 'timestamp' contains infinite values")
    if (values < 0).any():
        raise SchemaError("Timestamps must be Unix UTC seconds (non-negative)")
    if not np.equal(np.mod(values, 1), 0).all():
        raise SchemaError("Timestamps must have whole-second precision")
    if (values > np.iinfo("int64").max).any():
        raise SchemaError("Timestamps exceed the int64 range")
    frame["timestamp"] = values.astype("int64")

    if "is_organic" in frame.columns:
        frame["is_organic"] = _coerce_bool(frame["is_organic"])
    if "session_id" in frame.columns:
        frame["session_id"] = _clean_optional_string(frame["session_id"])
    if "split" in frame.columns:
        split = _clean_optional_string(frame["split"])
        invalid = split.dropna()[~split.dropna().isin(SPLITS)]
        if not invalid.empty:
            raise SchemaError("Unknown split value(s): " + ", ".join(sorted(invalid.unique())))
        frame["split"] = split

    for column in DERIVED_COLUMNS:
        if column in frame.columns:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            # -1 is the reserved sentinel for OOV ids when dropping is disabled.
            if numeric.isna().any() or (numeric % 1 != 0).any() or (numeric < -1).any():
                raise SchemaError(f"Column {column!r} must contain integers >= -1")
            frame[column] = numeric.astype("int64")

    ordered = [column for column in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS) if column in frame]
    ordered += [column for column in DERIVED_COLUMNS if column in frame]
    extras = [column for column in frame.columns if column not in ordered]
    return frame.loc[:, ordered + extras]


def sort_events(events: pd.DataFrame) -> pd.DataFrame:
    """Stable sort by ``(user_id, timestamp)`` and reset the index.

    A hidden original position column is used so that events with identical
    timestamps keep their input order.
    """

    frame = events.copy()
    frame["_row_order"] = np.arange(len(frame), dtype="int64")
    frame = frame.sort_values(
        ["user_id", "timestamp", "_row_order"], kind="stable", ignore_index=True
    )
    return frame.drop(columns="_row_order")


def assert_monotonic_time(events: pd.DataFrame) -> None:
    """Raise if timestamps decrease within any user (current row order)."""

    if len(events) < 2:
        return
    frame = events[["user_id", "timestamp"]]
    previous_user = frame["user_id"].shift()
    previous_time = frame["timestamp"].shift()
    same_user = frame["user_id"].eq(previous_user)
    backwards = same_user & frame["timestamp"].lt(previous_time)
    if backwards.any():
        row = int(np.flatnonzero(backwards.to_numpy())[0])
        raise SchemaError(
            "Timestamps must be non-decreasing within a user; "
            f"user {frame['user_id'].iloc[row]!r} goes back in time at row {row}"
        )


def find_duplicates(
    events: pd.DataFrame,
    keys: Iterable[str] = ("user_id", "item_id", "action_type", "timestamp"),
) -> pd.DataFrame:
    """Return rows that duplicate an earlier row on *keys*."""

    key_list = list(keys)
    missing = [column for column in key_list if column not in events.columns]
    if missing:
        raise SchemaError(f"Duplicate key columns are missing: {', '.join(missing)}")
    return events.loc[events.duplicated(subset=key_list, keep="first")]


def validate_events(
    events: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    require_sorted: bool = False,
    require_split: bool = False,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Validate and return the canonical representation of an event table."""

    frame = coerce_events(events)
    if frame.empty and not allow_empty:
        raise SchemaError("Event table is empty")
    if require_split:
        if "split" not in frame.columns:
            raise SchemaError("Column 'split' is required for this operation")
        if frame["split"].isna().any():
            raise SchemaError("Every event must have an assigned split")
    if require_sorted:
        assert_monotonic_time(frame)
    return frame


def compute_statistics(events: pd.DataFrame) -> dict[str, Any]:
    """Basic descriptive statistics for the *given* events.

    Callers must pass train events only when the statistics are used for
    vocabulary/filtering decisions; this function cannot know the split.
    """

    if events.empty:
        return {
            "n_events": 0,
            "n_users": 0,
            "n_items": 0,
            "n_actions": 0,
            "mean_length": 0.0,
            "median_length": 0.0,
            "p95_length": 0.0,
            "max_length": 0,
            "repeat_ratio": 0.0,
            "organic_ratio": None,
        }

    lengths = events.groupby("user_id", observed=True).size()
    repeats = events.duplicated(subset=["user_id", "item_id"], keep="first").mean()
    organic_ratio: float | None = None
    if "is_organic" in events.columns and events["is_organic"].notna().any():
        organic_ratio = float(events["is_organic"].dropna().astype(bool).mean())

    return {
        "n_events": len(events),
        "n_users": int(events["user_id"].nunique()),
        "n_items": int(events["item_id"].nunique()),
        "n_actions": int(events["action_type"].nunique()),
        "mean_length": float(lengths.mean()),
        "median_length": float(lengths.median()),
        "p95_length": float(lengths.quantile(0.95)),
        "max_length": int(lengths.max()),
        "repeat_ratio": float(repeats),
        "organic_ratio": organic_ratio,
    }


def split_counts(events: pd.DataFrame) -> dict[str, int]:
    """Event counts per split (empty split -> 0)."""

    if "split" not in events.columns:
        raise SchemaError("Column 'split' is required for split counts")
    counts = events["split"].value_counts()
    return {name: int(counts.get(name, 0)) for name in SPLITS}
