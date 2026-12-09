"""Synthetic scenarios and the common E1 temporal protocol."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
from src.common.config import config_hash, deep_merge, get_in, load_config
from src.common.paths import resolve_path
from src.data.dataset import NextItemExample, make_evaluation_examples
from src.data.preprocess import preprocess_events, reindex_splits
from src.data.splits import global_temporal_split, split_boundaries_from_quantiles, split_summary
from src.synthetic.generator import generate_to_disk


@dataclass(frozen=True)
class Scenario:
    name: str
    synthetic: dict[str, Any]


def scenarios(config: Mapping[str, Any], presets: Sequence[str] | None = None) -> list[Scenario]:
    names = list(presets) if presets else list(get_in(config, "experiment.presets", []))
    overrides = get_in(config, "experiment.synthetic", {})

    def load_preset(name: str) -> dict[str, Any]:
        base = load_config(f"configs/synthetic/{name}.yaml")["synthetic"]
        return deep_merge(base, overrides)

    result = [Scenario(name, load_preset(name)) for name in names]
    grid = get_in(config, "experiment.factorial", {})
    if grid and not presets:
        base = load_preset(grid["base_preset"])
        for noise, persistence, separation in itertools.product(
            grid["noise"], grid["p_stay"], grid["distinguishability"]
        ):
            name = f"grid_n{noise:g}_p{persistence:g}_d{separation:g}".replace(".", "p")
            spec = {
                **base,
                "preset": name,
                "noise": noise,
                "p_stay": persistence,
                "distinguishability": separation,
            }
            result.append(Scenario(name, spec))
    if not result or len({scenario.name for scenario in result}) != len(result):
        raise ValueError("E1 needs at least one scenario and unique scenario names")
    return result


def synthetic_files(root: Path, scenario: Scenario, seed: int) -> tuple[Path, Path]:
    digest = config_hash(scenario.synthetic)[:16]
    parent = root / scenario.name / digest
    destination = parent / str(seed)
    prefix = f"{scenario.name}__s{seed}"
    events = destination / f"{prefix}__events.csv"
    truth = destination / f"{prefix}__ground_truth.csv"
    if not (events.is_file() and truth.is_file()):
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent) as temporary:
            staged = Path(temporary) / "dataset"
            generate_to_disk({"synthetic": scenario.synthetic}, seed=seed, output_dir=staged)
            try:
                staged.rename(destination)
            except OSError:
                if not (events.is_file() and truth.is_file()):
                    raise
    return events, truth


@dataclass(frozen=True)
class PreparedDataset:
    scenario: Scenario
    train: pd.DataFrame
    val: pd.DataFrame
    val_examples: list[NextItemExample]
    test_examples: list[NextItemExample]
    n_items: int
    history_states: pd.DataFrame
    metadata: dict[str, Any]
    events: pd.DataFrame | None = None


def prepare_dataset(
    config: Mapping[str, Any],
    scenario: Scenario,
    seed: int,
    data_dir: Path | None = None,
    *,
    include_history_features: bool = False,
    include_events: bool = False,
) -> PreparedDataset:
    root = data_dir or resolve_path(get_in(config, "paths.synthetic", "data/synthetic")) / "e1"
    events_path, truth_path = synthetic_files(root, scenario, seed)
    raw = pd.read_csv(events_path)
    split_cfg = get_in(config, "experiment.split", {})
    gap = int(split_cfg.get("gap_seconds", 0))
    train_end, val_end = split_boundaries_from_quantiles(
        raw,
        train_quantile=float(split_cfg["train_quantile"]),
        val_quantile=float(split_cfg["val_quantile"]),
        gap=gap,
    )
    frame = global_temporal_split(raw, train_end, gap, val_end, require_nonempty=True)
    train, preprocess = preprocess_events(frame.loc[frame["split"] == "train"], config)
    if train.empty:
        raise ValueError(f"Train k-core is empty for {scenario.name}, seed={seed}")

    raw_summary = split_summary(frame)
    future = frame.loc[frame["split"] != "train"].drop_duplicates(config["data"]["dedup_keys"])
    clean = pd.concat([train, future], ignore_index=True)
    indexed, oov, items, users = reindex_splits(clean, train, config)
    val_examples = make_evaluation_examples(
        indexed, config, target_split="val", history_splits=("train", "gap"), targets="last"
    )
    test_examples = make_evaluation_examples(
        indexed, config, targets="last", include_history_features=include_history_features
    )
    if not val_examples or not test_examples:
        raise ValueError(
            f"GTS produced {len(val_examples)} val and {len(test_examples)} test examples "
            f"for {scenario.name}, seed={seed}"
        )
    truth = pd.read_csv(truth_path, usecols=["seq_id", "timestamp", "state_id"])
    truth["user_idx"] = truth["seq_id"].map(users.token_to_idx)
    truth = truth.dropna(subset=["user_idx"]).set_index(["user_idx", "timestamp"])
    index = [(example.user_idx, example.history_end_timestamp) for example in test_examples]
    history_states = truth.loc[index, ["state_id"]].reset_index()
    metadata = {
        "split_protocol": "gts",
        "boundaries": {"t_train_end": train_end, "t_val_end": val_end, "gap_seconds": gap},
        "raw_split": raw_summary,
        "split": split_summary(indexed),
        "preprocess_train": preprocess.as_dict(),
        "oov": {name: report.as_dict() for name, report in oov.items()},
        "n_items": len(items),
        "n_train_users": len(users),
        "n_val_users": len(val_examples),
        "n_test_users": len(test_examples),
    }
    compact = ["user_idx", "item_idx", "timestamp"]
    if include_history_features:
        compact.append("action_type")
    return PreparedDataset(
        scenario,
        indexed.loc[indexed["split"] == "train", compact].reset_index(drop=True),
        indexed.loc[indexed["split"] == "val", compact].reset_index(drop=True),
        val_examples,
        test_examples,
        len(items),
        history_states,
        metadata,
        indexed if include_events else None,
    )
