from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.training.search import (
    SearchError,
    expand_grid,
    hyperparameter_search,
)


def test_expand_grid_is_deterministic() -> None:
    grid = {"b": [1, 2], "a": ["x", "y"]}
    candidates = expand_grid(grid)
    assert candidates == [
        {"a": "x", "b": 1},
        {"a": "x", "b": 2},
        {"a": "y", "b": 1},
        {"a": "y", "b": 2},
    ]


def test_search_selects_best_candidate() -> None:
    result = hyperparameter_search(
        lambda params: params,
        {"x": [0, 1, 2, 3]},
        lambda model: -((model["x"] - 2) ** 2),
    )
    assert result.best_params == {"x": 2}
    assert result.best_value == 0.0
    assert len(result.trials) == 4
    assert all(trial.status == "ok" for trial in result.trials)


def test_search_budget_limits_trials() -> None:
    result = hyperparameter_search(
        lambda params: params,
        {"x": list(range(10))},
        lambda model: float(model["x"]),
        budget=3,
        seed=7,
    )
    assert len(result.trials) == 3
    assert len({trial.params["x"] for trial in result.trials}) == 3


def test_search_logs_csv_and_json(tmp_path: Path) -> None:
    result = hyperparameter_search(
        lambda params: params,
        {"x": [0, 1]},
        lambda model: (float(model["x"]), {"accuracy": float(model["x"])}),
    )
    csv_path = result.save_log(tmp_path / "trials.csv")
    assert csv_path.exists()
    assert "param_x" in csv_path.read_text(encoding="utf-8")

    json_path = result.save_log(tmp_path / "trials.json")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["best_params"] == {"x": 1}
    assert len(payload["trials"]) == 2


def test_failed_trials_are_isolated() -> None:
    def objective(model: dict) -> float:
        if model["x"] == 1:
            raise RuntimeError("boom")
        return float(model["x"])

    result = hyperparameter_search(
        lambda params: params,
        {"x": [0, 1, 2]},
        objective,
    )
    assert result.best_params == {"x": 2}
    assert [trial.status for trial in result.trials] == ["ok", "failed", "ok"]
    assert result.trials[1].error is not None

    with pytest.raises(RuntimeError, match="boom"):
        hyperparameter_search(
            lambda params: params,
            {"x": [1]},
            objective,
            fail_fast=True,
        )


def test_search_accepts_mapping_objective_and_minimizes() -> None:
    result = hyperparameter_search(
        lambda params: params,
        {"x": [1, 3, 5]},
        lambda model: {"value": abs(model["x"] - 3)},
        maximize=False,
    )
    assert result.best_params == {"x": 3}
    assert result.best_value == 0.0


def test_invalid_search_inputs_are_rejected() -> None:
    with pytest.raises(SearchError):
        expand_grid({"x": []})
    with pytest.raises(SearchError):
        hyperparameter_search(lambda params: params, {"x": [1]}, lambda model: 1.0, budget=0)
    with pytest.raises(SearchError):
        hyperparameter_search(
            lambda params: params,
            {"x": [1]},
            lambda model: {"metric": 1.0},
            fail_fast=True,
        )
    with pytest.raises(SearchError):
        hyperparameter_search(
            lambda params: params,
            {"x": [1]},
            lambda model: (1.0, {}, 2),
            fail_fast=True,
        )
