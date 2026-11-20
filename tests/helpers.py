"""Helpers for tests (kept out of conftest to avoid double imports)."""

from __future__ import annotations

import pandas as pd


def build_events(rows: list[tuple[str, str, str, int]]) -> pd.DataFrame:
    """Build a canonical event table from ``(user, item, action, timestamp)``."""

    return pd.DataFrame(rows, columns=["user_id", "item_id", "action_type", "timestamp"])
