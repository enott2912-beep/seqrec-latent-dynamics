from __future__ import annotations

import numpy as np
import pytest
from src.evaluation.ranking import (
    RankingError,
    coverage_at_k,
    evaluate_ranking,
    mask_history_scores,
    ndcg_at_k,
    rank_of_target,
    recall_at_k,
    reciprocal_rank,
    top_k_indices,
)


def test_ideal_and_inverted_ranking() -> None:
    ideal = [0.9, 0.5, 0.1]
    assert rank_of_target(ideal, 0) == 1
    assert recall_at_k(ideal, 0, 1) == 1.0
    assert ndcg_at_k(ideal, 0, 1) == 1.0
    assert reciprocal_rank(ideal, 0) == 1.0

    assert rank_of_target(ideal, 2) == 3
    assert recall_at_k(ideal, 2, 2) == 0.0
    assert ndcg_at_k(ideal, 2, 2) == 0.0
    assert reciprocal_rank(ideal, 2) == pytest.approx(1.0 / 3.0)


def test_rank_is_optimistic_for_ties() -> None:
    scores = [0.5, 0.9, 0.5]
    assert rank_of_target(scores, 0) == 2
    assert rank_of_target(scores, 2) == 2


def test_top_k_is_stable_and_truncated() -> None:
    scores = [0.2, 0.8, 0.8, 0.1]
    assert top_k_indices(scores, 2).tolist() == [1, 2]
    assert top_k_indices(scores, 10).size == 4


def test_evaluate_ranking_reports_per_user_and_coverage() -> None:
    scores = np.array(
        [
            [0.9, 0.5, 0.1, 0.0, 0.0],
            [0.1, 0.9, 0.5, 0.0, 0.0],
            [0.1, 0.2, 0.3, 0.4, 0.5],
        ]
    )
    report = evaluate_ranking(scores, targets=[0, 2, 4], ks=(1, 3))
    assert report.per_user["rank"].tolist() == [1, 2, 1]
    assert report.metrics["recall@1"] == pytest.approx(2.0 / 3.0)
    assert report.metrics["recall@3"] == 1.0
    assert report.metrics["ndcg@1"] == pytest.approx(2.0 / 3.0)
    assert report.metrics["mrr"] == pytest.approx((1.0 + 0.5 + 1.0) / 3.0)
    assert report.metrics["coverage@1"] == pytest.approx(3.0 / 5.0)
    assert report.metrics["coverage@3"] == 1.0
    assert report.metrics["n_users"] == 3.0


def test_repeat_policy_excludes_history_and_target() -> None:
    scores = [0.9, 0.8, 0.1]
    history = (0,)
    masked = mask_history_scores(scores, history, repeat_policy="exclude")
    assert np.isneginf(masked[0])
    assert rank_of_target(masked, 1) == 1

    report = evaluate_ranking(
        [scores],
        targets=[0],
        ks=(1, 2),
        histories=[history],
        repeat_policy="exclude",
        n_items=3,
    )
    assert report.per_user.loc[0, "rank"] == 4
    assert report.metrics["recall@1"] == 0.0
    assert report.metrics["recall@2"] == 0.0


def test_repeat_policy_allow_keeps_history() -> None:
    report = evaluate_ranking(
        [[0.9, 0.8, 0.1]],
        targets=[0],
        ks=(1,),
        histories=[(0,)],
        repeat_policy="allow",
    )
    assert report.metrics["recall@1"] == 1.0


def test_coverage_uses_full_catalog_denominator() -> None:
    scores = [[0.9, 0.8, 0.1, 0.0], [0.9, 0.2, 0.1, 0.0]]
    assert coverage_at_k(scores, 1) == pytest.approx(1.0 / 4.0)
    assert coverage_at_k(scores, 2) == pytest.approx(2.0 / 4.0)
    assert coverage_at_k(scores, 2, n_items=10) == pytest.approx(2.0 / 10.0)


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(RankingError):
        rank_of_target([0.1, 0.2], 2)
    with pytest.raises(RankingError):
        recall_at_k([0.1, 0.2], 0, 0)
    with pytest.raises(RankingError):
        mask_history_scores([0.1], None, repeat_policy="sometimes")
    with pytest.raises(RankingError):
        evaluate_ranking([[0.1, 0.2]], targets=[])
    with pytest.raises(RankingError):
        evaluate_ranking([[0.1, 0.2]], targets=[3])
    with pytest.raises(RankingError):
        evaluate_ranking([[0.1, np.nan]], targets=[0])
