from __future__ import annotations

import numpy as np
import pytest
from src.evaluation.stats import (
    StatsError,
    bootstrap_ci,
    compare_systems,
    summarize,
    wilcoxon_test,
)


def test_constant_bootstrap_interval() -> None:
    result = bootstrap_ci([2.0, 2.0, 2.0], n_boot=50, seed=1)
    assert result.estimate == 2.0
    assert result.lower == 2.0
    assert result.upper == 2.0


def test_bootstrap_ci_contains_mean_and_is_reproducible() -> None:
    values = np.arange(1, 21, dtype=float)
    first = bootstrap_ci(values, n_boot=200, seed=7)
    second = bootstrap_ci(values, n_boot=200, seed=7)
    assert first == second
    assert first.lower <= first.estimate <= first.upper
    assert first.n_samples == 20


def test_wilcoxon_detects_consistent_shift() -> None:
    a = np.arange(1, 9, dtype=float)
    b = a - 1.0
    result = wilcoxon_test(a, b)
    assert result.p_value < 0.05
    assert result.n_pairs == 8


def test_wilcoxon_all_zero_differences() -> None:
    result = wilcoxon_test([1.0, 2.0], [1.0, 2.0])
    assert result.statistic == 0.0
    assert result.p_value == 1.0


def test_compare_systems_reports_difference_and_test() -> None:
    a = [0.5, 0.6, 0.7, 0.8, 0.9]
    b = [0.1, 0.2, 0.3, 0.4, 0.5]
    result = compare_systems(a, b, n_boot=100, seed=3)
    assert result.mean_difference == pytest.approx(0.4)
    assert result.difference_ci.lower > 0.0
    assert result.test.p_value < 0.1


def test_summarize_returns_mean_std_and_ci() -> None:
    summary = summarize([1.0, 2.0, 3.0], n_boot=50, seed=2)
    assert summary["mean"] == 2.0
    assert summary["std"] == pytest.approx(1.0)
    assert summary["n"] == 3.0
    assert summary["ci_lower"] <= 2.0 <= summary["ci_upper"]


def test_invalid_stats_inputs_are_rejected() -> None:
    with pytest.raises(StatsError):
        bootstrap_ci([])
    with pytest.raises(StatsError):
        bootstrap_ci([1.0], n_boot=0)
    with pytest.raises(StatsError):
        wilcoxon_test([1.0], [1.0, 2.0])
    with pytest.raises(StatsError):
        compare_systems([np.nan], [1.0])
