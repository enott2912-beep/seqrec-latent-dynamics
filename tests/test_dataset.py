from __future__ import annotations

import pandas as pd
import pytest
from src.data.dataset import (
    DatasetError,
    assert_no_future_in_history,
    examples_to_frame,
    make_evaluation_examples,
    make_next_item_examples,
    make_training_examples,
)


def indexed_events() -> pd.DataFrame:
    """One user with two train events, one val and one test event."""

    return pd.DataFrame(
        {
            "user_id": ["u1"] * 4,
            "item_id": ["a", "b", "c", "d"],
            "action_type": ["v"] * 4,
            "timestamp": [10, 20, 30, 40],
            "user_idx": [0] * 4,
            "item_idx": [0, 1, 2, 3],
            "split": ["train", "train", "val", "test"],
        }
    )


def test_test_history_uses_past_splits_only() -> None:
    examples = make_next_item_examples(
        indexed_events(),
        target_split="test",
        history_splits=("train", "gap", "val"),
        max_history_len=10,
        targets="last",
    )
    assert len(examples) == 1
    example = examples[0]
    assert example.target_item_idx == 3
    assert example.history_item_idx == (0, 1, 2)
    assert example.history_end_timestamp == 30
    assert example.target_position == 3
    assert_no_future_in_history(examples)


def test_history_is_sliced_to_last_l_items() -> None:
    examples = make_next_item_examples(
        indexed_events(),
        target_split="test",
        history_splits=("train", "gap", "val"),
        max_history_len=2,
        targets="last",
    )
    assert examples[0].history_item_idx == (1, 2)


def test_target_split_can_be_excluded_from_history() -> None:
    examples = make_next_item_examples(
        indexed_events(),
        target_split="test",
        history_splits=("train",),
        max_history_len=10,
        targets="last",
    )
    assert examples[0].history_item_idx == (0, 1)


def test_min_history_length_filters_examples() -> None:
    examples = make_next_item_examples(
        indexed_events(),
        target_split="test",
        history_splits=("train",),
        max_history_len=10,
        min_history_len=3,
        targets="last",
    )
    assert examples == []


def test_training_examples_are_prefixes() -> None:
    events = indexed_events()
    events["split"] = "train"
    examples = make_training_examples(events, max_history_len=10)
    assert [example.target_item_idx for example in examples] == [1, 2, 3]
    assert [example.history_item_idx for example in examples] == [
        (0,),
        (0, 1),
        (0, 1, 2),
    ]


def test_last_target_mode_returns_one_example_per_user() -> None:
    events = pd.concat(
        [
            indexed_events(),
            indexed_events().assign(user_id="u2", user_idx=1),
        ],
        ignore_index=True,
    )
    all_examples = make_next_item_examples(
        events,
        target_split=("val", "test"),
        history_splits=("train",),
        max_history_len=10,
        targets="all",
    )
    last_examples = make_next_item_examples(
        events,
        target_split=("val", "test"),
        history_splits=("train",),
        max_history_len=10,
        targets="last",
    )
    assert len(all_examples) == 4
    assert len(last_examples) == 2
    assert {example.user_idx for example in last_examples} == {0, 1}


def test_examples_to_frame_has_expected_columns() -> None:
    examples = make_evaluation_examples(indexed_events(), max_history_len=4)
    frame = examples_to_frame(examples)
    assert list(frame.columns) == [
        "user_idx",
        "target_item_idx",
        "target_timestamp",
        "target_position",
        "target_split",
        "history_length",
        "history_item_idx",
        "history_end_timestamp",
    ]
    assert frame.iloc[0]["history_length"] == 3


def test_oov_target_is_skipped() -> None:
    events = indexed_events()
    events.loc[3, "item_idx"] = -1
    examples = make_evaluation_examples(events)
    assert examples == []


def test_missing_reindexing_or_split_raises() -> None:
    events = indexed_events().drop(columns=["item_idx"])
    with pytest.raises(DatasetError, match="reindexed"):
        make_evaluation_examples(events)
    with pytest.raises(DatasetError, match="targets"):
        make_next_item_examples(
            indexed_events(),
            target_split="test",
            history_splits=("train",),
            targets="middle",
        )


def test_first_target_and_updated_history_use_only_prior_rows() -> None:
    events = indexed_events()
    last = events.iloc[[-1]].assign(item_idx=4, item_id="e", timestamp=50)
    events = pd.concat([events, last], ignore_index=True)
    near = make_evaluation_examples(events, targets="first")
    fixed = make_evaluation_examples(events, targets="last")
    updated = make_evaluation_examples(events, targets="last", history_splits=("train", "val", "test"))

    assert near[0].target_item_idx == 3
    assert (fixed[0].target_item_idx, fixed[0].target_position) == (
        updated[0].target_item_idx, updated[0].target_position,
    )
    assert fixed[0].history_item_idx == (0, 1, 2)
    assert updated[0].history_item_idx == (0, 1, 2, 3)
