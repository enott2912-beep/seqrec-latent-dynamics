"""Stage-1 smoke run: data layer end-to-end and the results contract.

This is not a scientific experiment. It builds a small in-memory event log,
runs preprocessing -> GTS -> train-only vocabularies -> test examples, and
writes a normal run record with ``git_commit`` and ``config_hash``. It proves
that the data layer and the artifact contract work before real models exist.

Usage::

    python -m experiments.e0_smoke --config configs/base.yaml --seed 42
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from src.common.config import load_config
from src.common.logging import configure_logging
from src.common.results import write_run_result
from src.common.seeding import set_seed
from src.data.dataset import assert_no_future_in_history, make_evaluation_examples
from src.data.preprocess import preprocess_events, reindex_splits
from src.data.splits import (
    global_temporal_split,
    split_boundaries_from_quantiles,
    split_summary,
    train_events,
)


def build_toy_events(seed: int = 42) -> pd.DataFrame:
    """Create a small, deterministic event log for the smoke run."""

    rng = np.random.default_rng(seed)
    n_users = 40
    n_items = 80
    actions = ("view", "click", "purchase")
    action_p = (0.7, 0.25, 0.05)
    start = 1_700_000_000
    rows: list[dict[str, Any]] = []

    for user in range(n_users):
        user_id = f"u{user:03d}"
        timestamp = start + int(rng.integers(0, 6 * 3600))
        for _ in range(int(rng.integers(25, 46))):
            timestamp += int(rng.integers(60, 3600))
            item = int(rng.zipf(1.5)) - 1 if rng.random() < 0.5 else int(rng.integers(0, n_items))
            rows.append(
                {
                    "user_id": user_id,
                    "item_id": f"i{item % n_items:04d}",
                    "action_type": str(rng.choice(actions, p=action_p)),
                    "timestamp": timestamp,
                    "is_organic": bool(rng.random() < 0.8),
                }
            )
    return pd.DataFrame(rows)


def run(config_path: str, seed: int | None = None, runs_dir: str | None = None) -> int:
    config = load_config(config_path)
    configure_logging(config.get("logging", {}).get("level", "INFO"))
    effective_seed = int(seed if seed is not None else config.get("project", {}).get("seed", 42))
    set_seed(effective_seed)

    started = time.perf_counter()
    raw = build_toy_events(effective_seed)
    clean, preprocess_stats = preprocess_events(raw, config)

    train_end, val_end = split_boundaries_from_quantiles(
        clean, train_quantile=0.6, val_quantile=0.8, gap=0
    )
    split_frame = global_temporal_split(clean, train_end, 0, val_end, require_nonempty=True)

    train = train_events(split_frame)
    indexed, oov_stats, item_vocab, user_vocab = reindex_splits(split_frame, train, config)
    examples = make_evaluation_examples(indexed, config)
    assert_no_future_in_history(examples)

    runtime = time.perf_counter() - started
    summary = split_summary(split_frame)
    metrics = {
        "n_train_events": summary["train"]["n_events"],
        "n_val_events": summary["val"]["n_events"],
        "n_test_events": summary["test"]["n_events"],
        "n_test_examples": len(examples),
        "n_items_in_vocab": len(item_vocab),
        "n_users_in_vocab": len(user_vocab),
        "oov_item_ratio": oov_stats["item"].oov_ratio,
        "oov_user_ratio": oov_stats["user"].oov_ratio,
    }
    artifacts = write_run_result(
        config,
        dataset="toy",
        model="data-smoke",
        preset="smoke",
        split="test",
        metrics=metrics,
        seed=effective_seed,
        runtime_sec=runtime,
        runs_dir=runs_dir,
        extra={
            "preprocess": preprocess_stats.as_dict(),
            "split": summary,
            "oov": {name: report.as_dict() for name, report in oov_stats.items()},
            "boundaries": {"t_train_end": train_end, "t_val_end": val_end, "gap_seconds": 0},
        },
    )
    print(f"run_id: {artifacts.run_id}")
    print(f"json:   {artifacts.json_path}")
    if artifacts.csv_path is not None:
        print(f"csv:    {artifacts.csv_path}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml", help="YAML config path")
    parser.add_argument("--seed", type=int, default=None, help="override project.seed")
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="override results/runs (useful for throwaway smoke checks)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run(args.config, seed=args.seed, runs_dir=args.runs_dir)


if __name__ == "__main__":
    sys.exit(main())
