from __future__ import annotations

import numpy as np
import pytest
from src.evaluation.states import (
    StateError,
    adjusted_rand_index,
    contingency_matrix,
    evaluate_states,
    fit_linear_probe,
    forward_backward,
    forward_filter,
    linear_probe_accuracy,
    normalized_mutual_info,
    viterbi,
)


def test_perfect_and_permuted_states_score_one() -> None:
    true = [0, 0, 1, 1, 2, 2]
    perfect = evaluate_states(true, true)
    assert perfect.accuracy == 1.0
    assert perfect.macro_f1 == 1.0
    assert perfect.ari == 1.0
    assert perfect.nmi == 1.0
    assert np.trace(perfect.confusion) == 6

    permuted = evaluate_states(true, [2, 2, 0, 0, 1, 1])
    assert permuted.accuracy == 1.0
    assert permuted.macro_f1 == 1.0
    assert permuted.mapping == {0: 1, 1: 2, 2: 0}


def test_partial_recovery_metrics() -> None:
    true = [0, 0, 0, 0, 1, 1, 1, 1]
    predicted = [0, 0, 1, 1, 1, 1, 1, 1]
    metrics = evaluate_states(true, predicted)
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.macro_f1 == pytest.approx((4.0 / 6.0 + 0.8) / 2.0)
    assert 0.0 < metrics.ari < 1.0
    assert 0.0 < metrics.nmi < 1.0
    counts, true_labels, predicted_labels = contingency_matrix(true, predicted)
    assert true_labels == (0, 1)
    assert predicted_labels == (0, 1)
    np.testing.assert_array_equal(counts, [[2, 2], [0, 4]])


def test_ari_and_nmi_are_permutation_invariant() -> None:
    true = [0, 0, 1, 1, 2, 2, 2]
    predicted = [2, 2, 0, 0, 1, 1, 1]
    assert adjusted_rand_index(true, predicted) == pytest.approx(1.0)
    assert normalized_mutual_info(true, predicted) == pytest.approx(1.0)


def test_viterbi_recovers_switching_path() -> None:
    start = np.log([0.9, 0.1])
    transition = np.log([[0.9, 0.1], [0.1, 0.9]])
    emission = np.log(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ]
    )
    assert viterbi(start, transition, emission).tolist() == [0, 0, 1, 1]


def test_forward_filter_and_forward_backward_agree_on_likelihood() -> None:
    start = np.array([0.6, 0.4])
    transition = np.array([[0.9, 0.1], [0.2, 0.8]])
    emission = np.array(
        [
            [0.9, 0.1],
            [0.2, 0.8],
            [0.3, 0.7],
        ]
    )
    posteriors, log_likelihood = forward_filter(np.log(start), np.log(transition), np.log(emission))
    np.testing.assert_allclose(posteriors.sum(axis=1), 1.0)
    assert posteriors[-1, 1] > 0.5

    gamma, transition_counts, backward_likelihood = forward_backward(start, transition, emission)
    np.testing.assert_allclose(gamma.sum(axis=1), 1.0)
    assert backward_likelihood == pytest.approx(log_likelihood)
    assert transition_counts.sum() == pytest.approx(2.0)


def test_linear_probe_learns_separable_clusters() -> None:
    train_features = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [10.0, 10.0], [10.0, 11.0]])
    train_labels = [0, 0, 0, 1, 1]
    test_features = np.array([[0.1, 0.2], [10.2, 9.8]])
    assert linear_probe_accuracy(train_features, train_labels, test_features, [0, 1]) == 1.0

    probe = fit_linear_probe(train_features, train_labels)
    assert probe.predict(test_features).tolist() == [0, 1]


def test_invalid_state_inputs_are_rejected() -> None:
    with pytest.raises(StateError):
        evaluate_states([0, 1], [0])
    with pytest.raises(StateError):
        evaluate_states([-1, 0], [0, 0])
    with pytest.raises(StateError):
        viterbi([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0, 0.0]])
    with pytest.raises(StateError):
        fit_linear_probe([[1.0], [2.0]], [0], alpha=0.0)
