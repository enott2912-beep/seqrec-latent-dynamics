from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from src.data.schema import (
    SchemaError,
    coerce_events,
    compute_statistics,
    find_duplicates,
    sort_events,
    validate_events,
)


def test_missing_required_column() -> None:
    frame = pd.DataFrame({"user_id": ["u"], "item_id": ["i"], "action_type": ["view"]})
    with pytest.raises(SchemaError, match="timestamp"):
        coerce_events(frame)


def test_coercion_and_dtypes() -> None:
    frame = pd.DataFrame(
        {
            "user_id": [1, " 2 "],
            "item_id": [10, 20],
            "action_type": [" click ", "view"],
            "timestamp": [100.0, "200"],
            "is_organic": ["yes", 0],
        }
    )
    canonical = coerce_events(frame)
    assert canonical["user_id"].tolist() == ["1", "2"]
    assert canonical["item_id"].tolist() == ["10", "20"]
    assert canonical["action_type"].tolist() == ["click", "view"]
    assert canonical["timestamp"].dtype == np.dtype("int64")
    assert canonical["is_organic"].tolist() == [True, False]


@pytest.mark.parametrize(
    "bad",
    [
        {"user_id": [" "], "item_id": ["i"], "action_type": ["v"], "timestamp": [1]},
        {"user_id": ["u"], "item_id": ["i"], "action_type": ["v"], "timestamp": [1.5]},
        {"user_id": ["u"], "item_id": ["i"], "action_type": ["v"], "timestamp": [-1]},
        {"user_id": ["u"], "item_id": ["i"], "action_type": ["v"], "timestamp": ["x"]},
    ],
)
def test_invalid_values_rejected(bad: dict) -> None:
    with pytest.raises(SchemaError):
        coerce_events(pd.DataFrame(bad))


def test_monotonic_time_validation(base_events: pd.DataFrame) -> None:
    shuffled = base_events.iloc[::-1].reset_index(drop=True)
    with pytest.raises(SchemaError, match="non-decreasing"):
        validate_events(shuffled, require_sorted=True)
    assert len(validate_events(sort_events(shuffled), require_sorted=True)) == len(base_events)


def test_find_duplicates() -> None:
    frame = pd.DataFrame(
        {
            "user_id": ["u", "u", "u"],
            "item_id": ["i", "i", "j"],
            "action_type": ["view", "view", "view"],
            "timestamp": [1, 1, 2],
        }
    )
    duplicates = find_duplicates(frame)
    assert len(duplicates) == 1
    assert duplicates.iloc[0]["item_id"] == "i"


def test_unknown_split_label() -> None:
    frame = pd.DataFrame(
        {
            "user_id": ["u"],
            "item_id": ["i"],
            "action_type": ["view"],
            "timestamp": [1],
            "split": ["holdout"],
        }
    )
    with pytest.raises(SchemaError, match="Unknown split"):
        coerce_events(frame)


def test_statistics_are_descriptive(base_events: pd.DataFrame) -> None:
    frame = base_events.assign(is_organic=[True, False] * 12)
    stats = compute_statistics(frame)
    assert stats["n_events"] == 24
    assert stats["n_users"] == 4
    assert stats["n_items"] == 3
    assert 0.0 < stats["repeat_ratio"] < 1.0
    assert stats["organic_ratio"] == pytest.approx(0.5)
