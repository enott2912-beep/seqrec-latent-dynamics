"""Runtime, latency, parameter-count and peak-memory measurements.

Measurements are deliberately generic: wrap a zero-argument callable (e.g. a
model's ``predict_scores`` on a fixed history) and get a report compatible with
the run-result contract (``runtime_sec``, ``peak_mem_mb``, ``n_params``).
"""

from __future__ import annotations

import time
import tracemalloc
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EfficiencyReport:
    runtime_sec: float
    latency_p50_sec: float
    latency_p95_sec: float
    latency_mean_sec: float
    n_calls: int
    n_params: int | None
    peak_mem_mb: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "runtime_sec": self.runtime_sec,
            "latency_p50_sec": self.latency_p50_sec,
            "latency_p95_sec": self.latency_p95_sec,
            "latency_mean_sec": self.latency_mean_sec,
            "n_calls": self.n_calls,
            "n_params": self.n_params,
            "peak_mem_mb": self.peak_mem_mb,
        }


def percentile(values: np.ndarray | list[float] | tuple[float, ...], q: float) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("Cannot compute a percentile of an empty sample")
    if not 0.0 <= float(q) <= 100.0:
        raise ValueError("q must be in [0, 100]")
    return float(np.percentile(array, float(q)))


def count_parameters(model: Any) -> int:
    """Count floating-point entries in NumPy arrays owned by *model*.

    Models may expose an explicit ``n_params`` or ``n_parameters`` attribute;
    otherwise the object graph in ``__dict__`` is traversed (without cycles).
    Sparse matrices contribute their stored non-zeros.
    """

    explicit = getattr(model, "n_params", None)
    if explicit is None:
        explicit = getattr(model, "n_parameters", None)
    if explicit is not None:
        return int(explicit)

    seen: set[int] = set()
    total = 0

    def visit(value: Any) -> None:
        nonlocal total
        if value is None or isinstance(value, (str, bytes, int, float, bool)):
            return
        identifier = id(value)
        if identifier in seen:
            return
        seen.add(identifier)
        if isinstance(value, np.ndarray):
            if np.issubdtype(value.dtype, np.number):
                total += int(value.size)
            return
        if isinstance(value, Mapping):
            for item in value.values():
                visit(item)
            return
        if isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                visit(item)
            return
        if hasattr(value, "nnz") and hasattr(value, "tocsr"):
            total += int(value.nnz)
            return
        if hasattr(value, "__dict__"):
            for item in vars(value).values():
                visit(item)

    visit(model)
    return total


def measure_efficiency(
    fn: Callable[[], Any],
    *,
    repeats: int = 10,
    warmup: int = 1,
    n_params: int | None = None,
) -> EfficiencyReport:
    """Time *fn* and record p50/p95 latency, wall time and peak memory."""

    if int(repeats) <= 0:
        raise ValueError("repeats must be positive")
    if int(warmup) < 0:
        raise ValueError("warmup must be non-negative")

    for _ in range(int(warmup)):
        fn()

    latencies: list[float] = []
    tracemalloc.start()
    try:
        for _ in range(int(repeats)):
            started = time.perf_counter()
            fn()
            latencies.append(time.perf_counter() - started)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    samples = np.asarray(latencies, dtype=float)
    return EfficiencyReport(
        runtime_sec=float(samples.sum()),
        latency_p50_sec=percentile(samples, 50.0),
        latency_p95_sec=percentile(samples, 95.0),
        latency_mean_sec=float(samples.mean()),
        n_calls=int(samples.size),
        n_params=n_params,
        peak_mem_mb=float(peak / (1024.0 * 1024.0)),
    )
