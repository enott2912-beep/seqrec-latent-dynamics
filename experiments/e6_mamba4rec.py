"""Fit Mamba4Rec on the frozen synthetic and real transfer cohorts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from experiments.e1_data import Scenario, prepare_dataset
from experiments.e1_synthetic import run_one
from experiments.e4_real import prepare as prepare_real
from experiments.e6_transfer import KEYS, read_run
from src.common.config import deep_merge, load_config
from src.common.logging import configure_logging
from src.common.paths import resolve_path

CONFIG = "configs/experiments/e6_mamba4rec.yaml"
SYNTHETIC = {"easy", "normal", "hard"}
MODEL = "mamba4rec"


def baseline(spec: dict, dataset: str, seed: int) -> tuple[dict, Path]:
    if dataset in SYNTHETIC:
        runs = resolve_path(spec["e1_runs"])
        tables = resolve_path(spec["e1_tables"])
        (path,) = runs.glob(f"*/synthetic__mostpop__{dataset}__s{seed}__*.json")
        tables = tables / path.parent.name
    else:
        for config_path in (spec["e4_config"], *spec["additional_e4_configs"]):
            config = load_config(config_path)
            if dataset in config["experiment"]["datasets"]:
                runs = resolve_path(config["paths"]["runs"])
                tables = resolve_path(config["paths"]["tables"])
                break
        else:
            raise ValueError(f"No baseline configuration for {dataset}")
        (path,) = runs.glob(f"{dataset}__mostpop__{dataset}__s{seed}__*.json")
    record = read_run(path)
    return record, tables / record["extra"]["per_user"]


def fit(spec: dict, paths: dict[str, Path], name: str, seed: int) -> None:
    record, per_user = baseline(spec, name, seed)
    original = record["config"]
    search = original["experiment"]["search"]
    neural = original["experiment"]["neural"]
    overrides = {
        "paths": {key: str(path) for key, path in paths.items()},
        "experiment": {
            "models": [MODEL],
            "search": {"grids": {MODEL: search["grids"]["sasrec"]}},
            "neural": {
                MODEL: spec[MODEL],
                "training": {"device": "cuda"},
            },
        },
    }
    if neural["sasrec"]["max_seq_len"] != spec[MODEL]["max_seq_len"]:
        raise ValueError(f"{name} seed {seed}: baseline uses a different training history cap")
    config = deep_merge(original, overrides)
    domain = None
    if name in SYNTHETIC:
        scenario = Scenario(name, original["experiment"]["run"]["synthetic"])
        data = prepare_dataset(config, scenario, seed)
    else:
        domain = config["dataset_source"]["domain"]
        data = prepare_real(config, seed)
    actual = pd.DataFrame(
        [(row.user_idx, row.target_timestamp, row.target_item_idx) for row in data.test_examples],
        columns=KEYS,
    )
    expected = pd.read_csv(per_user, usecols=KEYS)[KEYS]
    pd.testing.assert_frame_equal(actual, expected)
    run_one(
        config, data, model_name=MODEL, seed=seed, paths=paths, max_examples=None,
        resume=True, domain=domain, write_csv=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    spec = config["experiment"]
    if args.dataset not in spec["datasets"] or args.seed not in spec["seeds"]:
        parser.error("Dataset and seed must be in the transfer matrix")
    configure_logging(str(config["logging"]["level"]))
    paths = {key: resolve_path(config["paths"][key]) for key in ("runs", "tables", "checkpoints")}
    fit(spec, paths, args.dataset, args.seed)


if __name__ == "__main__":
    main()
