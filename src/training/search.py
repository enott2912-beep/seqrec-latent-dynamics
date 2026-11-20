"""Deterministic hyperparameter search with a fixed trial budget.

The same ``budget`` must be used for every model family so comparisons are
fair (see ``PLAN.md``). A full grid is expanded deterministically; if the
budget is smaller than the grid, a seeded random subset is evaluated. Every
trial is logged to CSV/JSON for auditing.
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.paths import resolve_path


class SearchError(ValueError):
    """Raised for invalid grids, budgets or objective outputs."""


@dataclass(frozen=True)
class TrialRecord:
    trial_id: int
    params: dict[str, Any]
    value: float | None
    metrics: dict[str, float]
    status: str
    runtime_sec: float
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "params": dict(self.params),
            "value": self.value,
            "metrics": dict(self.metrics),
            "status": self.status,
            "runtime_sec": self.runtime_sec,
            "error": self.error,
        }


@dataclass
class SearchResult:
    best_params: dict[str, Any] | None
    best_value: float | None
    maximize: bool
    trials: list[TrialRecord] = field(default_factory=list)

    def as_frame(self) -> pd.DataFrame:
        rows = []
        for trial in self.trials:
            row = {
                "trial_id": trial.trial_id,
                "value": trial.value,
                "status": trial.status,
                "runtime_sec": trial.runtime_sec,
                "error": trial.error,
            }
            row.update({f"param_{key}": value for key, value in trial.params.items()})
            row.update({f"metric_{key}": value for key, value in trial.metrics.items()})
            rows.append(row)
        return pd.DataFrame(rows)

    def save_log(self, path: str | Path) -> Path:
        destination = resolve_path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix.lower() == ".json":
            payload = {
                "best_params": self.best_params,
                "best_value": self.best_value,
                "maximize": self.maximize,
                "trials": [trial.as_dict() for trial in self.trials],
            }
            destination.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        else:
            self.as_frame().to_csv(destination, index=False, lineterminator="\n")
        return destination


def expand_grid(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Deterministic Cartesian product of a parameter grid."""

    if not grid:
        return [{}]
    keys = sorted(grid)
    values = []
    for key in keys:
        candidates = list(grid[key])
        if not candidates:
            raise SearchError(f"Parameter {key!r} has an empty candidate list")
        values.append(candidates)
    return [dict(zip(keys, combination, strict=True)) for combination in itertools.product(*values)]


def _parse_objective(output: Any) -> tuple[float, dict[str, float]]:
    if isinstance(output, Mapping):
        if "value" not in output:
            raise SearchError("Objective mapping must contain a 'value' key")
        metrics = {
            str(key): float(value)
            for key, value in output.items()
            if key != "value" and isinstance(value, (int, float, np.floating))
        }
        return float(output["value"]), metrics
    if isinstance(output, tuple):
        if len(output) != 2:
            raise SearchError("Objective tuples must be (value, metrics)")
        value, metrics = output
        return float(value), {str(key): float(item) for key, item in dict(metrics).items()}
    return float(output), {}


def hyperparameter_search(
    model_factory: Callable[[dict[str, Any]], Any],
    param_grid: Mapping[str, Sequence[Any]],
    evaluate_model: Callable[[Any], float | Mapping[str, Any] | tuple[float, dict[str, float]]],
    *,
    budget: int | None = None,
    maximize: bool = True,
    seed: int = 42,
    log_path: str | Path | None = None,
    fail_fast: bool = False,
) -> SearchResult:
    """Evaluate candidates under a fixed budget and return the best trial."""

    candidates = expand_grid(param_grid)
    if budget is not None:
        if int(budget) <= 0:
            raise SearchError("budget must be positive")
        if int(budget) < len(candidates):
            rng = np.random.default_rng(int(seed))
            indices = np.sort(rng.choice(len(candidates), size=int(budget), replace=False))
            candidates = [candidates[int(index)] for index in indices]

    result = SearchResult(best_params=None, best_value=None, maximize=bool(maximize))
    best_value: float | None = None
    for trial_id, params in enumerate(candidates):
        started = time.perf_counter()
        try:
            model = model_factory(dict(params))
            output = evaluate_model(model)
            value, metrics = _parse_objective(output)
            status = "ok"
            error = None
        except Exception as exc:  # trial isolation is intentional
            if fail_fast:
                raise
            value = None
            metrics = {}
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
        runtime = time.perf_counter() - started
        result.trials.append(
            TrialRecord(
                trial_id=trial_id,
                params=dict(params),
                value=value,
                metrics=metrics,
                status=status,
                runtime_sec=runtime,
                error=error,
            )
        )
        if value is None:
            continue
        if best_value is None or (value > best_value if maximize else value < best_value):
            best_value = value
            result.best_params = dict(params)
            result.best_value = value

    if log_path is not None:
        result.save_log(log_path)
    return result
