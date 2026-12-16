"""Run a reproducible real-data benchmark with CPU and per-GPU queues."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd

from experiments.e1_data import PreparedDataset, Scenario
from experiments.e1_synthetic import CLASSIC_MODELS, _build_neural, _write_per_user, run_one
from src.common.config import config_hash, deep_merge, load_config
from src.common.logging import configure_logging, get_logger
from src.common.paths import resolve_path
from src.data.adapters.real_events import sample_events
from src.data.dataset import assert_no_future_in_history, make_evaluation_examples
from src.data.loaders.common import connect, parquet, write_json
from src.data.preprocess import preprocess_events, reindex_splits
from src.data.splits import global_temporal_split, split_summary

CONFIG = "configs/experiments/e4_real.yaml"
LOGGER = get_logger("experiments.e4_real")
FEATURE_MODELS = {
    "sasrec_actions": "actions",
    "sasrec_time": "gaps",
    "sasrec_shuffled": "shuffled_gaps",
}


def dataset_config(base: dict, name: str) -> dict:
    return deep_merge(base, load_config(f"configs/datasets/{name}.yaml"))


def sample_path(config: dict, seed: int) -> Path:
    source = config["dataset_source"]
    raw = resolve_path(source["raw"]).stat()
    cache = config_hash({
        "source": source, "split": config["split"], "seed": seed,
        "min_user_events": config["data"]["min_user_events"],
        "raw": [raw.st_size, raw.st_mtime_ns],
    })[:12]
    return resolve_path(f"data/processed/e4/{source['name']}_s{seed}_{cache}.parquet")


def prepare(config: dict, seed: int, *, include_events: bool = False) -> PreparedDataset:
    source = config["dataset_source"]
    path = sample_path(config, seed)
    if not path.is_file():
        sample_events(source, config["split"], seed, path, config["data"]["min_user_events"])
    with connect() as db:
        raw = db.execute(f"""
            SELECT user_id, item_id, timestamp, action_type FROM {parquet(path)}
            ORDER BY user_id, source_time, item_id, action_type
        """).df()
    frame = global_temporal_split(raw, config=config)
    train, stats = preprocess_events(frame.loc[frame["split"] == "train"], config)
    future = frame.loc[frame["split"] != "train"].drop_duplicates(config["data"]["dedup_keys"])
    if train.empty:
        raise ValueError(f"{source['name']}: empty training cohort after k-core")
    indexed, oov, items, users = reindex_splits(
        pd.concat([train, future], ignore_index=True), train, config
    )
    val_examples = make_evaluation_examples(
        indexed, config, target_split="val", history_splits=("train", "gap"),
        targets="last", include_history_features=True,
    )
    test_examples = make_evaluation_examples(
        indexed, config, targets="last", include_history_features=True,
    )
    if not val_examples or not test_examples:
        raise ValueError(f"{source['name']}: empty evaluation cohort")
    for examples in (val_examples, test_examples):
        assert_no_future_in_history(examples)
    columns = ["user_idx", "item_idx", "timestamp", "action_type"]
    metadata = {
        "domain": source["domain"], "split_protocol": "gts",
        "boundaries": config["split"], "raw_split": split_summary(frame),
        "split": split_summary(indexed), "preprocess_train": stats.as_dict(),
        "oov": {name: counts.as_dict() for name, counts in oov.items()},
        "n_items": len(items), "n_train_users": len(users),
        "n_val_users": len(val_examples), "n_test_users": len(test_examples),
        "history_length_quantiles": pd.Series(
            [x.history_length for x in test_examples]
        ).quantile([0, 0.25, 0.5, 0.75, 1]).to_dict(),
        "repeat_rate": sum(x.target_item_idx in x.history_item_idx for x in test_examples)
        / len(test_examples),
    }
    return PreparedDataset(
        Scenario(source["name"], {}), indexed.loc[indexed["split"] == "train", columns],
        indexed.loc[indexed["split"] == "val", columns], val_examples, test_examples,
        len(items), pd.DataFrame(), metadata, indexed if include_events else None,
    )


def neural_builder(name: str, n_items: int, params: dict, training: dict):
    variants = {**FEATURE_MODELS, "sasrec_absolute_time": "absolute_time"}
    if name not in variants:
        return _build_neural(name, n_items, params, training)

    import torch

    from experiments.e3_features import EventFeatures, PrefixBatches
    from src.common.seeding import set_seed
    from src.models.nn_common import RecommendationLoss
    from src.models.sasrec import SASRec
    from src.training.loop import TrainingConfig, train_model

    variant = variants[name]

    class FeatureSASRec(SASRec):
        def fit(self, train, val=None, *, n_items=None, validation_score=None, resume_validation_training=False):
            cfg = self.training_config
            set_seed(cfg.seed, check_hash_seed=False)
            self.features = EventFeatures(train, variant, self.max_seq_len, cfg.seed)
            self.n_actions = len(self.features.actions)
            self.temporal_dim = self.features.temporal_dim
            self._ensure_built(n_items)
            options = dict(seed=cfg.seed, batch_size=cfg.batch_size, workers=cfg.num_workers)
            train_loader = PrefixBatches(train, self.features).loader(training=True, **options)
            val_loader = PrefixBatches(val, self.features).loader(training=False, **options)
            loss = RecommendationLoss(
                self.loss_mode, self.n_items, n_negatives=self.n_negatives,
                temperature=self.temperature,
            )
            self.training_history_ = train_model(
                self, train_loader, val_loader, loss, cfg, validation_score=validation_score,
                resume_validation_training=resume_validation_training,
            )
            self.eval()
            return self

        def predict_examples_batch(self, examples):
            device = next(self.parameters()).device
            batch = {key: value.to(device) for key, value in self.features.test_batch(examples).items()}
            with torch.no_grad():
                return self(**batch).cpu().numpy()

    return FeatureSASRec(
        n_items=n_items, training_config=TrainingConfig.from_mapping(training), **params
    )


def report(paths: dict[str, Path], expected: set[tuple]) -> None:
    rows = []
    for path in paths["runs"].glob("*.json"):
        run = json.loads(path.read_text())
        rows.append({
            "dataset": run["dataset"], "domain": run["extra"]["domain"],
            "seed": run["seed"], "model": run["model"], **run["metrics"],
        })
    runs = pd.DataFrame(rows)
    keys = ["dataset", "seed", "model"]
    actual = set(runs[keys].itertuples(index=False, name=None))
    if actual != expected or len(runs) != len(expected):
        raise ValueError(f"Invalid coverage of E4 runs. Missing: {expected - actual}")
    baseline = runs.loc[runs["model"] == "mostpop", ["dataset", "seed", "ndcg@10"]]
    runs = runs.merge(
        baseline.rename(columns={"ndcg@10": "mostpop_ndcg"}), on=["dataset", "seed"],
        validate="many_to_one",
    )
    runs["delta_vs_mostpop"] = runs["ndcg@10"] - runs["mostpop_ndcg"]
    summary = runs.groupby(["dataset", "domain", "model"], as_index=False).agg(
        mean_ndcg=("ndcg@10", "mean"), sd_ndcg=("ndcg@10", "std"),
        mean_delta=("delta_vs_mostpop", "mean"), sd_delta=("delta_vs_mostpop", "std"),
        mean_recall=("recall@10", "mean"), n_seeds=("seed", "size"),
        median_search_sec=("search_sec", "median"),
    )
    from scipy.stats import t

    margin = t.ppf(0.975, summary["n_seeds"] - 1) * summary["sd_delta"] / summary["n_seeds"]**0.5
    summary["delta_ci_lower"] = summary["mean_delta"] - margin
    summary["delta_ci_upper"] = summary["mean_delta"] + margin
    summary["rank"] = summary.groupby("dataset")["mean_ndcg"].rank(ascending=False, method="min")
    _write_per_user(paths["tables"] / "e4_real.csv", runs.sort_values(keys))
    _write_per_user(paths["tables"] / "e4_by_domain.csv", summary.sort_values(["dataset", "rank"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--dataset", choices=("yambda", "retailrocket", "mbd"), action="append")
    parser.add_argument("--gpu", action="append", default=[])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--worker", nargs=3, metavar=("DATASET", "SEED", "CPU_OR_GPU"))
    args = parser.parse_args()
    base = load_config(args.config)
    exp = base["experiment"]
    configure_logging(str(base["logging"]["level"]))
    names = args.dataset or exp["datasets"]
    paths = {name: resolve_path(base["paths"][name]) for name in ("runs", "tables", "checkpoints")}
    if args.dataset:
        suffix = "-".join(names)
        paths = {name: path / suffix for name, path in paths.items()}
    models = {
        "cpu": [model for model in exp["models"] if model in CLASSIC_MODELS],
        "gpu": [model for model in exp["models"] if model not in CLASSIC_MODELS],
    }
    if args.worker:
        name, seed_text, lane_type = args.worker
        seed = int(seed_text)
        config = dataset_config(base, name)
        for model in FEATURE_MODELS:
            config["experiment"]["neural"][model] = dict(exp["neural"]["sasrec"])
        dataset = prepare(config, seed)
        for model in models[lane_type]:
            run_one(
                config, dataset, model_name=model, seed=seed, paths=paths, max_examples=None,
                resume=True, domain=config["dataset_source"]["domain"],
                neural_builder=neural_builder, write_csv=False,
            )
        return

    cells = list(product(names, exp["seeds"]))
    for name, seed in cells:
        config = dataset_config(base, name)
        dataset = prepare(config, seed)
        write_json(paths["tables"] / f"{name}_s{seed}" / "data_checks.json", dataset.metadata)
        LOGGER.info(
            "%s seed=%d: %d train users, %d items, %d validation targets, %d test targets",
            name, seed, dataset.metadata["n_train_users"], dataset.n_items,
            len(dataset.val_examples), len(dataset.test_examples),
        )
        del dataset
    if args.prepare_only:
        return
    if not args.gpu or len(set(args.gpu)) != len(args.gpu):
        parser.error("Pass at least one distinct --gpu")

    def lane(kind: str, gpu: str, assigned: list[tuple]) -> list[tuple]:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        failed = []
        for name, seed in assigned:
            logs = paths["tables"] / f"{name}_s{seed}"
            command = [sys.executable, "-m", "experiments.e4_real", "--config", args.config]
            for selected in args.dataset or []:
                command.extend(("--dataset", selected))
            command.extend(("--worker", name, str(seed), kind))
            with (logs / f"{kind}.log").open("a") as log:
                result = subprocess.run(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            if result.returncode:
                failed.append((name, seed, kind))
                LOGGER.error("%s seed=%d failed on %s", name, seed, kind)
        return failed

    with ThreadPoolExecutor(max_workers=2 + len(args.gpu)) as pool:
        tasks = [pool.submit(lane, "cpu", "", cells[index::2]) for index in range(2)]
        tasks += [
            pool.submit(lane, "gpu", gpu, cells[index::len(args.gpu)])
            for index, gpu in enumerate(args.gpu)
        ]
        failed = [cell for task in tasks for cell in task.result()]
    if failed:
        raise SystemExit(f"Failed E4 workers: {failed}")
    report(paths, set(product(names, exp["seeds"], exp["models"])))


if __name__ == "__main__":
    main()
