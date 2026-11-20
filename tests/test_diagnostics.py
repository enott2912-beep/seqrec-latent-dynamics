from __future__ import annotations

import numpy as np
import pytest
from src.evaluation.diagnostics import (
    DiagnosticError,
    evaluate_diagnostics,
    negative_log_likelihood,
    top1_accuracy,
)


def test_nll_matches_hand_computation() -> None:
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    values = negative_log_likelihood(probabilities, [0, 1])
    np.testing.assert_allclose(values, [-np.log(0.7), -np.log(0.8)])


def test_nll_clips_zero_probability() -> None:
    values = negative_log_likelihood([[0.0, 1.0]], [0], eps=1e-6)
    assert values[0] == pytest.approx(-np.log(1e-6))


def test_top1_accuracy() -> None:
    scores = [[0.9, 0.1, 0.0], [0.1, 0.2, 0.7], [0.5, 0.4, 0.1]]
    assert top1_accuracy(scores, [0, 0, 0]) == pytest.approx(2.0 / 3.0)


def test_evaluate_diagnostics_accepts_separate_scores() -> None:
    probabilities = np.array([[0.6, 0.4], [0.4, 0.6]])
    report = evaluate_diagnostics(
        probabilities,
        targets=[0, 1],
        scores=np.array([[0.9, 0.1], [0.1, 0.9]]),
        user_ids=["a", "b"],
    )
    assert report.metrics["top1_accuracy"] == 1.0
    assert report.metrics["nll"] == pytest.approx(-np.log(0.6))
    assert report.per_user["user_id"].tolist() == ["a", "b"]


def test_invalid_diagnostics_are_rejected() -> None:
    with pytest.raises(DiagnosticError):
        negative_log_likelihood([[0.5, 0.5]], [2])
    with pytest.raises(DiagnosticError):
        negative_log_likelihood([[0.5, np.nan]], [0])
    with pytest.raises(DiagnosticError):
        top1_accuracy([[0.5, 0.5]], [0, 1])
    with pytest.raises(DiagnosticError):
        evaluate_diagnostics([[0.5, 0.5]], [0], scores=[[0.5, 0.5, 0.0]])
