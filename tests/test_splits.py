from __future__ import annotations

import pandas as pd
import pytest
from src.data.splits import (
    SplitError,
    assert_no_time_leakage,
    global_temporal_split,
    split_boundaries_from_quantiles,
    split_summary,
    train_statistics,
)

from tests.helpers import build_events


def test_split_boundaries_and_gap() -> None:
    frame = build_events(
        [
            ("u1", f"i{position}", "v", timestamp)
            for position, timestamp in enumerate([100, 200, 250, 300, 350, 400, 500])
        ]
    )
    split = global_temporal_split(frame, t_train_end=200, gap=100, t_val_end=400)
    assert split["split"].tolist() == [
        "train",
        "train",
        "gap",
        "gap",
        "val",
        "val",
        "test",
    ]
    summary = split_summary(split)
    assert summary["train"]["n_events"] == 2
    assert summary["gap"]["n_events"] == 2
    assert summary["val"]["n_events"] == 2
    assert summary["test"]["n_events"] == 1


def test_zero_gap_and_inclusive_bounds() -> None:
    frame = build_events(
        [
            ("u1", f"i{position}", "v", timestamp)
            for position, timestamp in enumerate([100, 300, 301, 500])
        ]
    )
    split = global_temporal_split(frame, t_train_end=300, gap=0, t_val_end=400)
    assert split.loc[split["timestamp"] == 300, "split"].tolist() == ["train"]
    assert split.loc[split["timestamp"] == 301, "split"].tolist() == ["val"]
    assert split.loc[split["timestamp"] == 500, "split"].tolist() == ["test"]
    assert split.loc[split["timestamp"] == 100, "split"].tolist() == ["train"]


def test_invalid_boundaries_rejected() -> None:
    frame = build_events([("u", "i", "v", 1)])
    with pytest.raises(SplitError):
        global_temporal_split(frame, t_train_end=100, gap=0, t_val_end=100)
    with pytest.raises(SplitError):
        global_temporal_split(frame, t_train_end=100, gap=-1, t_val_end=200)


def test_empty_required_split_rejected() -> None:
    frame = build_events([("u1", "i", "v", 10), ("u1", "i", "v", 20)])
    with pytest.raises(SplitError, match="Empty required split"):
        global_temporal_split(frame, t_train_end=10, gap=0, t_val_end=20)
    split = global_temporal_split(
        frame, t_train_end=10, gap=0, t_val_end=20, require_nonempty=False
    )
    assert split_summary(split)["test"]["n_events"] == 0


def test_leakage_detection_on_tampered_labels() -> None:
    frame = pd.DataFrame(
        {
            "user_id": ["u", "u", "u"],
            "item_id": ["i", "j", "k"],
            "action_type": ["v", "v", "v"],
            "timestamp": [100, 300, 500],
            "split": ["train", "val", "test"],
        }
    )
    assert_no_time_leakage(frame, gap=0)
    tampered = frame.copy()
    tampered.loc[0, "timestamp"] = 400
    with pytest.raises(SplitError, match="leakage"):
        assert_no_time_leakage(tampered, gap=0)


def test_gap_leakage_uses_gap_seconds() -> None:
    frame = pd.DataFrame(
        {
            "user_id": ["u", "u"],
            "item_id": ["i", "j"],
            "action_type": ["v", "v"],
            "timestamp": [100, 150],
            "split": ["train", "val"],
        }
    )
    with pytest.raises(SplitError, match="leakage"):
        assert_no_time_leakage(frame, gap=100, require_nonempty=False)
    assert_no_time_leakage(frame, gap=0, require_nonempty=False)


def test_train_statistics_ignore_future_events(base_events: pd.DataFrame) -> None:
    split = global_temporal_split(base_events, 300, 0, 500)
    baseline = train_statistics(split)

    future = build_events(
        [("u99", "future-item", "purchase", 10_000), ("u1", "future-item", "view", 10_001)]
    )
    extended = pd.concat([split, future], ignore_index=True)
    extended["split"] = extended["split"].fillna("test")
    assert train_statistics(extended) == baseline

    only_train = split.loc[split["split"] == "train"].reset_index(drop=True)
    assert train_statistics(only_train) == baseline


def test_quantile_boundaries_leave_three_nonempty_splits() -> None:
    frame = build_events([("u1", f"i{position}", "v", position) for position in range(100)])
    train_end, val_end = split_boundaries_from_quantiles(frame)
    split = global_temporal_split(frame, train_end, 0, val_end)
    summary = split_summary(split)
    assert summary["train"]["n_events"] > 0
    assert summary["val"]["n_events"] > 0
    assert summary["test"]["n_events"] > 0
