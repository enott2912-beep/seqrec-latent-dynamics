from __future__ import annotations

import numpy as np
import pytest
from src.evaluation.changepoints import ChangepointError, evaluate_changepoints


def flags(n_events: int, positions: list[int]) -> np.ndarray:
    array = np.zeros(n_events, dtype=bool)
    array[positions] = True
    return array


def test_exact_changepoint_gives_f1_one() -> None:
    metrics = evaluate_changepoints(flags(20, [7]), flags(20, [7]))
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.mean_delay == 0.0
    assert metrics.n_false_alarms == 0


def test_window_allows_small_delay() -> None:
    metrics = evaluate_changepoints(flags(20, [7]), flags(20, [10]))
    assert metrics.f1 == 1.0
    assert metrics.mean_delay == 3.0
    assert metrics.mean_absolute_delay == 3.0


def test_prediction_outside_window_is_a_false_alarm() -> None:
    metrics = evaluate_changepoints(flags(20, [7]), flags(20, [11]))
    assert metrics.recall == 0.0
    assert metrics.precision == 0.0
    assert metrics.f1 == 0.0
    assert metrics.n_false_alarms == 1
    assert metrics.false_alarms_per_100 == pytest.approx(5.0)


def test_one_to_one_matching_and_missed_changepoints() -> None:
    metrics = evaluate_changepoints([5, 6], [5], window=3, n_events=20)
    assert metrics.n_detected == 1
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.precision == 1.0


def test_boolean_arrays_and_index_arrays_are_equivalent() -> None:
    from_flags = evaluate_changepoints(flags(10, [2, 8]), flags(10, [2, 8]))
    from_indices = evaluate_changepoints([2, 8], [2, 8], n_events=10)
    assert from_flags.as_dict() == from_indices.as_dict()


def test_no_changes_and_no_predictions_is_perfect() -> None:
    metrics = evaluate_changepoints(flags(10, []), flags(10, []))
    assert metrics.f1 == 1.0


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ChangepointError):
        evaluate_changepoints(flags(10, [1]), flags(9, [1]))
    with pytest.raises(ChangepointError):
        evaluate_changepoints([10], [1], n_events=10)
    with pytest.raises(ChangepointError):
        evaluate_changepoints([1], [1], window=-1, n_events=10)
    with pytest.raises(ChangepointError):
        evaluate_changepoints([], [], n_events=0)
