from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from src.common.config import (
    ConfigError,
    apply_overrides,
    config_hash,
    deep_merge,
    load_config,
    save_config,
)
from src.common.results import read_run, write_run_result
from src.common.run import make_run_id
from src.common.seeding import set_seed


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    override = {"a": {"y": 5}, "c": 4}
    merged = deep_merge(base, override)
    assert merged == {"a": {"x": 1, "y": 5}, "b": 3, "c": 4}
    assert base == {"a": {"x": 1, "y": 2}, "b": 3}


def test_config_hash_is_order_independent() -> None:
    first = {"b": 2, "a": {"y": 1, "x": 2}}
    second = {"a": {"x": 2, "y": 1}, "b": 2}
    assert config_hash(first) == config_hash(second)
    assert config_hash(first, length=8) == config_hash(second)[:8]
    assert config_hash(first) != config_hash({"b": 3, "a": {"y": 1, "x": 2}})


def test_load_config_extends_and_overrides(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        yaml.safe_dump({"project": {"seed": 1}, "data": {"max_seq_len": 10}}),
        encoding="utf-8",
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        yaml.safe_dump(
            {
                "extends": "base.yaml",
                "project": {"seed": 2},
                "data": {"min_user_events": 3},
            }
        ),
        encoding="utf-8",
    )
    config = load_config(child, overrides=["data.max_seq_len=20", "split.gap_seconds=5"])
    assert config["project"]["seed"] == 2
    assert config["data"] == {
        "max_seq_len": 20,
        "min_user_events": 3,
    }
    assert config["split"]["gap_seconds"] == 5


def test_invalid_override_rejected() -> None:
    with pytest.raises(ConfigError):
        apply_overrides({"a": 1}, ["not-a-pair"])
    with pytest.raises(ConfigError):
        apply_overrides({"a": 1}, ["a.b=2"])


def test_save_config_round_trip(tmp_path: Path) -> None:
    config = {"project": {"seed": 3}, "data": {"drop_oov": True}}
    path = save_config(config, tmp_path / "resolved.yaml")
    loaded = load_config(path)
    assert loaded == config


def test_set_seed_reproducible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    set_seed(123)
    first = np.random.random(3).tolist()
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    set_seed(123)
    second = np.random.random(3).tolist()
    assert first == second


def test_set_seed_rejects_conflicting_hash_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONHASHSEED", "999")
    with pytest.raises(RuntimeError, match="PYTHONHASHSEED"):
        set_seed(1)


def test_make_run_id() -> None:
    run_id = make_run_id("My Data", "GRU4Rec", "easy", 42, "ABCDEF123456")
    assert run_id == "my-data__gru4rec__easy__s42__abcdef12"
    with pytest.raises(ValueError):
        make_run_id("d", "m", "p", -1, "abc")


def test_write_run_result_contract(tmp_path: Path) -> None:
    config = {
        "project": {"seed": 7},
        "results": {"hash_length": 8, "write_csv": True},
        "paths": {"runs": "unused"},
    }
    artifacts = write_run_result(
        config,
        dataset="toy",
        model="markov",
        preset="easy",
        split="test",
        metrics={"recall@10": 0.5, "mrr": 0.25},
        seed=7,
        runtime_sec=1.5,
        peak_mem_mb=42.0,
        n_params=10,
        runs_dir=tmp_path,
    )
    assert artifacts.json_path.exists()
    assert artifacts.csv_path is not None and artifacts.csv_path.exists()

    payload = read_run(artifacts.run_id, runs_dir=tmp_path)
    assert payload["run_id"] == artifacts.run_id
    assert payload["config_hash"] == config_hash(config)
    assert "git_commit" in payload
    assert payload["metrics"] == {"mrr": 0.25, "recall@10": 0.5}
    assert payload["config"]["project"]["seed"] == 7
    assert payload["environment"]["python"]

    rows = list(csv.DictReader(artifacts.csv_path.open(encoding="utf-8")))
    assert len(rows) == 2
    recall_row = next(row for row in rows if row["metric"] == "recall@10")
    mrr_row = next(row for row in rows if row["metric"] == "mrr")
    assert recall_row["K"] == "10"
    assert mrr_row["K"] == ""
    for field in ("run_id", "git_commit", "config_hash", "dataset", "preset", "model"):
        assert recall_row[field]


def test_write_run_result_rejects_unsafe_run_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        write_run_result(
            {"results": {"write_csv": False}},
            dataset="d",
            model="m",
            preset="p",
            split="test",
            metrics={"mrr": 0.1},
            run_id="../escape",
            runs_dir=tmp_path,
        )


def test_run_json_is_valid_utf8(tmp_path: Path) -> None:
    artifacts = write_run_result(
        {"project": {"seed": 1}, "results": {"write_csv": False}},
        dataset="d",
        model="m",
        preset="p",
        split="test",
        metrics={"ndcg@100": 0.1},
        runs_dir=tmp_path,
    )
    payload = json.loads(artifacts.json_path.read_text(encoding="utf-8"))
    assert payload["metrics"]["ndcg@100"] == 0.1
