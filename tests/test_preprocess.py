from __future__ import annotations

import pandas as pd
import pytest
from src.data.preprocess import (
    PreprocessError,
    apply_item_vocabulary,
    fit_item_vocabulary,
    fit_vocabulary,
    preprocess_events,
    reindex_splits,
)
from src.data.splits import global_temporal_split, train_events

from tests.helpers import build_events


def test_duplicates_removed() -> None:
    frame = build_events(
        [
            ("u1", "i1", "view", 10),
            ("u1", "i1", "view", 10),
            ("u1", "i2", "view", 20),
        ]
    )
    clean, stats = preprocess_events(frame, {"data": {"min_user_events": 1, "min_item_events": 1}})
    assert stats.n_duplicates_removed == 1
    assert len(clean) == 2


def test_rare_filter_is_iterative_and_stable() -> None:
    frame = build_events(
        [
            ("u1", "a", "v", 1),
            ("u1", "b", "v", 2),
            ("u1", "c", "v", 3),
            ("u2", "a", "v", 1),
            ("u2", "b", "v", 2),
            ("u3", "c", "v", 3),
            ("u3", "d", "v", 4),
        ]
    )
    config = {
        "data": {
            "min_user_events": 2,
            "min_item_events": 2,
            "max_seq_len": 100,
            "filter_max_iterations": 20,
        }
    }
    clean, stats = preprocess_events(frame, config)
    assert set(clean["user_id"]) == {"u1", "u2"}
    assert set(clean["item_id"]) == {"a", "b"}
    assert stats.filter_iterations >= 2

    again, _ = preprocess_events(clean, config)
    pd.testing.assert_frame_equal(clean, again)


def test_length_limit_keeps_last_events_per_user() -> None:
    frame = build_events([("u1", f"i{position}", "v", position) for position in range(6)])
    clean, stats = preprocess_events(
        frame,
        {"data": {"min_user_events": 1, "min_item_events": 1, "max_seq_len": 3}},
    )
    assert clean["item_id"].tolist() == ["i3", "i4", "i5"]
    assert stats.max_seq_len == 3


def test_preprocessing_is_idempotent(base_events: pd.DataFrame, split_config: dict) -> None:
    first, _ = preprocess_events(base_events, split_config)
    second, _ = preprocess_events(first, split_config)
    pd.testing.assert_frame_equal(first, second)


def test_vocabulary_is_deterministic_and_count_ordered() -> None:
    frame = build_events(
        [
            ("u1", "b", "v", 1),
            ("u1", "a", "v", 2),
            ("u2", "b", "v", 3),
            ("u2", "c", "v", 4),
        ]
    )
    vocabulary = fit_vocabulary(frame, column="item_id", name="item")
    assert vocabulary.idx_to_token == ("b", "a", "c")
    assert vocabulary.token_to_idx == {"b": 0, "a": 1, "c": 2}


def test_vocabulary_rejects_non_train_rows(base_events: pd.DataFrame) -> None:
    split = global_temporal_split(base_events, 300, 0, 500)
    with pytest.raises(PreprocessError, match="train"):
        fit_item_vocabulary(split)


def test_oov_items_are_dropped_with_ratio(base_events: pd.DataFrame) -> None:
    split = global_temporal_split(base_events, 300, 0, 500)
    train = train_events(split)
    vocabulary = fit_item_vocabulary(train)
    assert set(vocabulary.token_to_idx) <= set(train["item_id"])

    mutated = split.copy()
    mutated.loc[mutated["split"] == "val", "item_id"] = "unseen"
    filtered, stats = apply_item_vocabulary(mutated, vocabulary, drop_oov=True)
    n_val = int((split["split"] == "val").sum())
    assert stats.oov_ratio == pytest.approx(n_val / len(mutated))
    assert stats.dropped == n_val
    assert "unseen" not in set(filtered["item_id"])

    kept, stats_kept = apply_item_vocabulary(mutated, vocabulary, drop_oov=False)
    assert stats_kept.dropped == 0
    unseen_rows = kept.loc[kept["item_id"] == "unseen", "item_idx"]
    assert (unseen_rows == -1).all()


def test_min_item_count_removes_rare_items() -> None:
    frame = build_events([("u1", "a", "v", 1), ("u1", "a", "v", 2), ("u1", "b", "v", 3)])
    vocabulary = fit_vocabulary(frame, column="item_id", name="item", min_count=2)
    assert vocabulary.token_to_idx == {"a": 0}


def test_reindex_splits_uses_train_vocabularies(
    base_events: pd.DataFrame, split_config: dict
) -> None:
    split = global_temporal_split(base_events, 300, 0, 500)
    train = train_events(split)
    indexed, reports, item_vocab, user_vocab = reindex_splits(split, train, split_config)
    assert indexed["item_idx"].min() >= 0
    assert indexed["user_idx"].min() >= 0
    # i3 never occurs in train, so its val/test occurrences are OOV by design.
    assert reports["item"].oov_ratio > 0.0
    assert reports["item"].dropped > 0
    assert set(indexed.loc[indexed["split"] == "train", "item_idx"]) <= set(range(len(item_vocab)))
    assert len(user_vocab) == 4
