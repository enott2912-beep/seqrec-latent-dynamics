"""Shared test fixtures and small deterministic event builders."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from tests.helpers import build_events


@pytest.fixture
def base_events() -> pd.DataFrame:
    rows: list[tuple[str, str, str, int]] = []
    items = ["i1", "i2", "i1", "i3", "i2", "i1"]
    for number, user in enumerate(("u1", "u2", "u3", "u4")):
        for position, item in enumerate(items):
            rows.append(
                (
                    user,
                    item,
                    "view" if position % 2 == 0 else "click",
                    100 + position * 100 + number * 10,
                )
            )
    return build_events(rows)


@pytest.fixture
def split_config() -> dict[str, Any]:
    """Minimal config that does not filter anything out."""

    return {
        "data": {
            "dedup_keys": ["user_id", "item_id", "action_type", "timestamp"],
            "min_user_events": 1,
            "min_item_events": 1,
            "max_seq_len": 200,
            "filter_max_iterations": 100,
            "min_item_count": 1,
            "drop_oov": True,
            "drop_unknown_users": True,
        },
        "split": {"t_train_end": None, "t_val_end": None, "gap_seconds": 0},
        "dataset": {"max_history_len": 4, "min_history_len": 1, "eval_targets": "last"},
        "results": {"hash_length": 8, "write_csv": True},
    }
