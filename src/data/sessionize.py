"""Session assignment by inactivity gaps.

A new session starts when the pause since the user's previous event is
strictly greater than the configured threshold. The threshold is always read
from the config (``sessionization.gap_seconds``) by callers.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from src.common.config import get_in
from src.common.logging import get_logger
from src.data.schema import sort_events, validate_events

LOGGER = get_logger("data.sessionize")


class SessionizeError(ValueError):
    """Raised for invalid sessionization settings."""


def sessionize_events(
    events: pd.DataFrame,
    gap_seconds: int | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    overwrite: bool = True,
) -> pd.DataFrame:
    """Assign deterministic ``session_id`` values from inactivity pauses.

    Parameters
    ----------
    gap_seconds:
        Pause threshold. ``None`` reads ``sessionization.gap_seconds`` from
        *config* (1800 seconds by default).
    overwrite:
        Recompute every session (default). With ``False``, existing non-null
        session ids are preserved and only missing values are filled.
    """

    if gap_seconds is None:
        gap_seconds = int(get_in(config, "sessionization.gap_seconds", 1800) if config else 1800)
    gap = int(gap_seconds)
    if gap < 0:
        raise SessionizeError("gap_seconds must be non-negative")

    frame = sort_events(validate_events(events))
    if not overwrite and "session_id" in frame.columns and frame["session_id"].notna().all():
        return frame

    if frame.empty:
        return frame

    previous = frame.groupby("user_id", observed=True)["timestamp"].diff()
    starts_new = previous.isna() | previous.gt(gap)
    session_numbers = starts_new.groupby(frame["user_id"], observed=True).cumsum().astype("int64")
    computed = frame["user_id"].astype("string") + ":s" + session_numbers.astype("string")

    if overwrite or "session_id" not in frame.columns:
        frame["session_id"] = computed
    else:
        frame["session_id"] = frame["session_id"].where(frame["session_id"].notna(), computed)

    LOGGER.info(
        "Sessionized %d events into %d sessions (gap=%ds)",
        len(frame),
        int(frame["session_id"].nunique()),
        gap,
    )
    return frame


def session_lengths(events: pd.DataFrame) -> pd.Series:
    """Return the number of events per assigned session."""

    if "session_id" not in events.columns:
        raise SessionizeError("Column 'session_id' is required")
    return events.groupby("session_id", observed=True).size().sort_index()
