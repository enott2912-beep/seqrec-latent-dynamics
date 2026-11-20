"""Writing experiment results to ``results/runs``.

Every run produces:

* a JSON file with the full config, metric mapping and environment info;
* one CSV row per metric in ``runs.csv`` for convenient table generation.

This contract is what later stages (tables, figures, statistics) consume.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common.config import config_hash
from src.common.logging import get_logger
from src.common.paths import resolve_path
from src.common.run import (
    environment_info,
    git_commit,
    git_is_dirty,
    make_run_id,
)

RUN_FIELDS = (
    "run_id",
    "git_commit",
    "config_hash",
    "dataset",
    "preset",
    "model",
    "seed",
    "split",
    "K",
    "metric",
    "value",
    "runtime_sec",
    "peak_mem_mb",
    "n_params",
)
_EXTRA_FIELDS = ("created_at", "git_dirty")
_K_PATTERN = re.compile(r"@(\d+)$")
_RUN_ID_PATTERN = re.compile(r"^[a-zA-Z0-9._-]+$")


@dataclass(frozen=True)
class RunArtifacts:
    run_id: str
    json_path: Path
    csv_path: Path | None


def _metric_k(metric: str, fallback: int | None) -> int | None:
    match = _K_PATTERN.search(metric)
    if match:
        return int(match.group(1))
    return fallback


def _numeric(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if math.isnan(number):
        return None
    return number


def _runs_dir(config: Mapping[str, Any], override: str | Path | None) -> Path:
    if override is not None:
        return resolve_path(override)
    paths = config.get("paths", {})
    raw = paths.get("runs", "results/runs") if isinstance(paths, Mapping) else "results/runs"
    return resolve_path(raw)


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    tmp_path.replace(path)


def _append_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = list(RUN_FIELDS) + [name for name in _EXTRA_FIELDS if name not in RUN_FIELDS]
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def write_run_result(
    config: Mapping[str, Any],
    *,
    dataset: str,
    model: str,
    preset: str,
    split: str,
    metrics: Mapping[str, float | int | None],
    seed: int | None = None,
    run_id: str | None = None,
    runtime_sec: float | None = None,
    peak_mem_mb: float | None = None,
    n_params: int | None = None,
    extra: Mapping[str, Any] | None = None,
    runs_dir: str | Path | None = None,
    write_csv: bool | None = None,
    k: int | None = None,
) -> RunArtifacts:
    """Persist one run and return the paths that were written."""

    if seed is None:
        seed_value = config.get("project", {}).get("seed", 0)
        seed = int(seed_value)
    seed = int(seed)

    results_cfg = config.get("results", {})
    if not isinstance(results_cfg, Mapping):
        results_cfg = {}
    hash_length = int(results_cfg.get("hash_length", 8))
    full_hash = config_hash(config)
    run_id = run_id or make_run_id(dataset, model, preset, seed, full_hash, hash_length=hash_length)
    if not _RUN_ID_PATTERN.match(run_id):
        raise ValueError(f"Unsafe run_id: {run_id!r}")

    if write_csv is None:
        write_csv = bool(results_cfg.get("write_csv", True))

    directory = _runs_dir(config, runs_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{run_id}.json"
    csv_path = directory / "runs.csv" if write_csv else None

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    commit = git_commit()
    dirty = git_is_dirty()
    normalized_metrics = {str(name): _numeric(value) for name, value in sorted(metrics.items())}

    payload: dict[str, Any] = {
        "run_id": run_id,
        "created_at": created_at,
        "git_commit": commit,
        "git_dirty": dirty,
        "config_hash": full_hash,
        "dataset": dataset,
        "preset": preset,
        "model": model,
        "seed": seed,
        "split": split,
        "runtime_sec": _numeric(runtime_sec),
        "peak_mem_mb": _numeric(peak_mem_mb),
        "n_params": n_params,
        "metrics": normalized_metrics,
        "environment": environment_info().as_dict(),
        "config": config,
    }
    if extra:
        payload["extra"] = dict(extra)

    _atomic_json(payload, json_path)

    if csv_path is not None:
        rows = [
            {
                "run_id": run_id,
                "git_commit": commit,
                "config_hash": full_hash,
                "dataset": dataset,
                "preset": preset,
                "model": model,
                "seed": seed,
                "split": split,
                "K": _metric_k(name, k),
                "metric": name,
                "value": value,
                "runtime_sec": _numeric(runtime_sec),
                "peak_mem_mb": _numeric(peak_mem_mb),
                "n_params": n_params,
                "created_at": created_at,
                "git_dirty": dirty,
            }
            for name, value in normalized_metrics.items()
        ]
        _append_csv(rows, csv_path)

    get_logger("results").info(
        "Run %s written: %s (metrics=%d, commit=%s, config_hash=%s)",
        run_id,
        json_path,
        len(normalized_metrics),
        commit[:8],
        full_hash[:hash_length],
    )
    return RunArtifacts(run_id=run_id, json_path=json_path, csv_path=csv_path)


def read_run(run_id: str, *, runs_dir: str | Path | None = None) -> dict[str, Any]:
    """Load a run JSON by id; useful for reruns and table generation."""

    if not _RUN_ID_PATTERN.match(run_id):
        raise ValueError(f"Unsafe run_id: {run_id!r}")
    directory = resolve_path(runs_dir) if runs_dir is not None else resolve_path("results/runs")
    path = directory / f"{run_id}.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
