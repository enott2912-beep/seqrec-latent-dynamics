from __future__ import annotations

import numpy as np
import pytest
from src.evaluation.efficiency import count_parameters, measure_efficiency, percentile


def test_percentile_known_values() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == 2.5
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 4.0


def test_measure_efficiency_reports_latencies_and_calls() -> None:
    calls = {"n": 0}

    def work() -> None:
        calls["n"] += 1
        np.arange(100).sum()

    report = measure_efficiency(work, repeats=3, warmup=2, n_params=10)
    assert calls["n"] == 5
    assert report.n_calls == 3
    assert report.latency_p95_sec >= report.latency_p50_sec
    assert report.runtime_sec >= 0.0
    assert report.peak_mem_mb >= 0.0
    assert report.n_params == 10
    assert set(report.as_dict()) == {
        "runtime_sec",
        "latency_p50_sec",
        "latency_p95_sec",
        "latency_mean_sec",
        "n_calls",
        "n_params",
        "peak_mem_mb",
    }


def test_count_parameters_walks_nested_arrays() -> None:
    class Model:
        def __init__(self) -> None:
            self.matrix = np.zeros((3, 4))
            self.nested = {"vector": np.ones(5)}
            self.label = "not-a-parameter"

    assert count_parameters(Model()) == 17


def test_count_parameters_prefers_explicit_value() -> None:
    class Model:
        n_params = 42

        def __init__(self) -> None:
            self.matrix = np.zeros(100)

    assert count_parameters(Model()) == 42


def test_invalid_efficiency_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)
    with pytest.raises(ValueError):
        measure_efficiency(lambda: None, repeats=0)
    with pytest.raises(ValueError):
        measure_efficiency(lambda: None, warmup=-1)
