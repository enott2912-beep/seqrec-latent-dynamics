"""Bootstrap confidence intervals and paired significance tests.

The protocol resamples **users**, not metric rows: pass one value per user.
A fixed seed makes every table reproducible. Paired comparisons use the
two-sided Wilcoxon signed-rank test on per-user differences.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import wilcoxon


class StatsError(ValueError):
    """Raised for malformed samples or test settings."""


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    lower: float
    upper: float
    alpha: float
    n_boot: int
    n_samples: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "alpha": self.alpha,
            "n_boot": self.n_boot,
            "n_samples": self.n_samples,
        }


@dataclass(frozen=True)
class WilcoxonResult:
    statistic: float
    p_value: float
    n_pairs: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "statistic": self.statistic,
            "p_value": self.p_value,
            "n_pairs": self.n_pairs,
        }


@dataclass(frozen=True)
class ComparisonResult:
    mean_a: float
    mean_b: float
    mean_difference: float
    difference_ci: BootstrapResult
    test: WilcoxonResult

    def as_dict(self) -> dict[str, Any]:
        return {
            "mean_a": self.mean_a,
            "mean_b": self.mean_b,
            "mean_difference": self.mean_difference,
            "difference_ci": self.difference_ci.as_dict(),
            "wilcoxon": self.test.as_dict(),
        }


def _as_values(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float).ravel()
    if array.size == 0:
        raise StatsError(f"{name} is empty")
    if np.isnan(array).any():
        raise StatsError(f"{name} contains NaN")
    return array


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    statistic: Callable[[np.ndarray], float] = np.mean,
) -> BootstrapResult:
    """Percentile bootstrap CI for a per-user statistic."""

    sample = _as_values(values, "values")
    if int(n_boot) <= 0:
        raise StatsError("n_boot must be positive")
    if not 0.0 < float(alpha) < 1.0:
        raise StatsError("alpha must be in (0, 1)")
    rng = np.random.default_rng(int(seed))
    estimates = np.empty(int(n_boot), dtype=float)
    n_samples = sample.size
    for index in range(int(n_boot)):
        draw = sample[rng.integers(0, n_samples, size=n_samples)]
        estimates[index] = float(statistic(draw))
    lower, upper = np.quantile(estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapResult(
        estimate=float(statistic(sample)),
        lower=float(lower),
        upper=float(upper),
        alpha=float(alpha),
        n_boot=int(n_boot),
        n_samples=n_samples,
    )


def wilcoxon_test(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    zero_method: str = "wilcox",
    alternative: str = "two-sided",
) -> WilcoxonResult:
    """Two-sided paired Wilcoxon test with a safe all-zero fallback."""

    first = _as_values(a, "a")
    second = _as_values(b, "b")
    if first.size != second.size:
        raise StatsError("Paired samples must have the same length")
    differences = first - second
    if np.allclose(differences, 0.0):
        return WilcoxonResult(statistic=0.0, p_value=1.0, n_pairs=int(first.size))
    result = wilcoxon(
        first,
        second,
        zero_method=zero_method,
        alternative=alternative,
        method="auto",
    )
    return WilcoxonResult(
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        n_pairs=int(first.size),
    )


def compare_systems(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> ComparisonResult:
    """Compare per-user metrics of two systems (``a - b``)."""

    first = _as_values(a, "a")
    second = _as_values(b, "b")
    if first.size != second.size:
        raise StatsError("Paired samples must have the same length")
    differences = first - second
    return ComparisonResult(
        mean_a=float(first.mean()),
        mean_b=float(second.mean()),
        mean_difference=float(differences.mean()),
        difference_ci=bootstrap_ci(differences, n_boot=n_boot, alpha=alpha, seed=seed),
        test=wilcoxon_test(first, second),
    )


def summarize(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Mean, standard deviation and bootstrap CI in one dictionary."""

    sample = _as_values(values, "values")
    interval = bootstrap_ci(sample, n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "mean": float(sample.mean()),
        "std": float(sample.std(ddof=1)) if sample.size > 1 else 0.0,
        "median": float(np.median(sample)),
        "n": float(sample.size),
        "ci_lower": interval.lower,
        "ci_upper": interval.upper,
    }
