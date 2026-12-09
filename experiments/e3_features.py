"""Compare nested SASRec event features on the fixed E2 synthetic splits."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from experiments.e1_data import prepare_dataset, scenarios
from experiments.e1_synthetic import _build_neural, _torch_runtime, _write_per_user, evaluate_examples
from experiments.e2_history import TARGET_KEYS
from src.common.config import deep_merge, load_config
from src.common.logging import configure_logging, get_logger
from src.common.paths import resolve_path
from src.common.results import write_run_result
from src.common.seeding import seed_worker, set_seed
from src.data.dataset import NextItemExample
from src.models.nn_common import RecommendationLoss
from src.training.loop import train_model

CONFIG = "configs/experiments/e3_features.yaml"
LOGGER = get_logger("experiments.e3_features")
COMPARISONS = {
    "actions": "items",
    "gaps": "actions",
    "absolute_time": "gaps",
    "shuffled_gaps": "actions",
    "gaps_vs_shuffle": "shuffled_gaps",
}


def e2_tables(preset: str, seed: int) -> Path:
    if (preset, seed) == ("normal", 42):
        return resolve_path("results/tables/e2_history_pilot")
    return resolve_path(f"results/tables/e2_history/{preset}_s{seed}")


class EventFeatures:
    def __init__(self, train: pd.DataFrame, variant: str, limit: int, seed: int) -> None:
        self.actions = {action: index for index, action in enumerate(sorted(train["action_type"].unique()))}
        self.limit = limit
        self.variant = variant
        self.temporal_dim = {"actions": 0, "gaps": 1, "absolute_time": 2, "shuffled_gaps": 1}[variant]
        self.time_center = float(train["timestamp"].mean())
        self.time_scale = max(float(train["timestamp"].std(ddof=0)), 1.0)
        self.shuffle_keys = np.random.default_rng(seed).random((4096, limit))

    def batch(
        self, items: np.ndarray, actions: np.ndarray, timestamps: np.ndarray,
        lengths: np.ndarray, row_ids: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        offsets = np.arange(items.shape[1])
        valid = offsets[None, :] < lengths[:, None]
        batch = {
            "sequences": torch.from_numpy(np.where(valid, items, -1)),
            "lengths": torch.from_numpy(lengths),
            "actions": torch.from_numpy(np.where(valid, actions, -1)),
        }
        if self.temporal_dim == 0:
            return batch
        # The first token has no observed preceding gap in this history.
        deltas = np.diff(timestamps, axis=1, prepend=timestamps[:, :1])
        gaps = np.floor(np.log2(1 + np.where(valid, deltas, 0))).clip(0, 24) / 24
        if self.variant == "shuffled_gaps":
            keys = np.where(valid, self.shuffle_keys[row_ids % len(self.shuffle_keys), :len(offsets)],
                            np.inf)
            keys[:, 0] = -1
            gaps = np.take_along_axis(gaps, np.argsort(keys, axis=1, kind="stable"), axis=1)
        features = [gaps]
        if self.temporal_dim == 2:
            features.append(np.where(valid, (timestamps - self.time_center) / self.time_scale, 0))
        batch["temporal"] = torch.from_numpy(np.stack(features, axis=-1).astype(np.float32))
        return batch

    def test_batch(self, examples: Sequence[NextItemExample]) -> dict[str, torch.Tensor]:
        lengths = np.array([example.history_length for example in examples], dtype=np.int64)
        items = np.zeros((len(examples), int(lengths.max())), dtype=np.int64)
        timestamps = np.zeros_like(items)
        actions = np.full_like(items, -1)
        for row, example in enumerate(examples):
            length = example.history_length
            items[row, :length] = example.history_item_idx
            timestamps[row, :length] = example.history_timestamps
            actions[row, :length] = [self.actions.get(action, -1) for action in example.history_actions]
        identities = np.array([example.user_idx for example in examples])
        return self.batch(items, actions, timestamps, lengths, identities)


class PrefixBatches:
    """Use every within-split next-item prefix with the same ordering as E2."""

    def __init__(self, events: pd.DataFrame, features: EventFeatures) -> None:
        events = events.sort_values(["user_idx", "timestamp"], kind="stable")
        self.items = events["item_idx"].to_numpy(dtype=np.int64)
        self.timestamps = events["timestamp"].to_numpy(dtype=np.int64)
        self.actions = events["action_type"].map(features.actions).fillna(-1).to_numpy(dtype=np.int64)
        self.features = features
        positions = events.groupby("user_idx", sort=False).cumcount().to_numpy(dtype=np.int64)
        self.ends = np.flatnonzero(positions > 0)
        self.lengths = np.minimum(positions[self.ends], features.limit)

    def collate(self, indices: list[int]) -> dict[str, torch.Tensor]:
        ends = self.ends[indices]
        lengths = self.lengths[indices]
        # Repeat the final observed position into padding before computing deltas.
        offsets = np.minimum(np.arange(lengths.max()), lengths[:, None] - 1)
        positions = ends[:, None] - lengths[:, None] + offsets
        batch = self.features.batch(
            self.items[positions], self.actions[positions], self.timestamps[positions], lengths, ends
        )
        batch["targets"] = torch.from_numpy(self.items[ends])
        return batch

    def loader(self, *, training: bool, seed: int, batch_size: int, workers: int) -> DataLoader:
        return DataLoader(
            range(len(self.ends)), batch_size=batch_size, shuffle=training,
            num_workers=workers, collate_fn=self.collate,
            generator=torch.Generator().manual_seed(seed) if training else None,
            worker_init_fn=seed_worker if workers else None,
        )


def run_variant(config: dict, preset: str, seed: int, variant: str) -> None:
    exp = config["experiment"]
    paths = config["paths"]
    tag = f"{preset}_s{seed}"
    tables = resolve_path(paths["tables"]) / tag
    summary = tables / f"{variant}.csv"
    if summary.is_file():
        LOGGER.info("Reusing %s", summary)
        return
    scenario, = scenarios(config, [preset])
    dataset = prepare_dataset(config, scenario, seed, include_history_features=True)
    examples = dataset.test_examples
    reference = e2_tables(preset, seed)
    item_scores = pd.read_csv(reference / "per_user/sasrec/length_100.csv")
    keys = pd.DataFrame(
        [(example.user_idx, example.target_timestamp, example.target_item_idx) for example in examples],
        columns=TARGET_KEYS,
    )
    if not keys.equals(item_scores[TARGET_KEYS]):
        raise ValueError(f"{tag}: E3 test targets differ from the E2 SASRec reference")
    limit = config["dataset"]["max_history_len"]
    features = EventFeatures(dataset.train, variant, limit, seed)
    spec = exp["scenario_parameters"][preset]
    params = {
        **exp["neural"]["sasrec"], "dropout": spec["dropout"],
        "n_actions": len(features.actions), "temporal_dim": features.temporal_dim,
    }
    training = {
        **exp["neural"]["training"], "seed": seed,
        "checkpoint_dir": resolve_path(paths["checkpoints"]) / tag / variant,
        "log_path": tables / f"training_{variant}.csv",
    }
    runtime = _torch_runtime(training)
    set_seed(seed, check_hash_seed=False)
    model = _build_neural("sasrec", dataset.n_items, params, training)
    model._ensure_built(dataset.n_items)
    training_config = model.training_config
    options = dict(seed=seed, batch_size=training_config.batch_size,
                   workers=training_config.num_workers)
    train = PrefixBatches(dataset.train, features).loader(training=True, **options)
    val = PrefixBatches(dataset.val, features).loader(training=False, **options)
    loss = RecommendationLoss(
        model.loss_mode, dataset.n_items, n_negatives=model.n_negatives,
        temperature=model.temperature,
    )
    LOGGER.info(
        "E3 %s %s: fitting SASRec on %s, %d test users verified against E2",
        tag, variant, runtime.get("gpu", runtime["device"]), len(examples),
    )
    started = time.perf_counter()
    model.training_history_ = train_model(model, train, val, loss, training_config)
    fit_seconds = time.perf_counter() - started
    device = next(model.parameters()).device
    model.eval()

    def score_batch(batch_examples: Sequence[NextItemExample]) -> np.ndarray:
        batch = {key: value.to(device) for key, value in features.test_batch(batch_examples).items()}
        with torch.no_grad():
            return model(**batch).cpu().numpy()

    ranking = exp["ranking"]
    metrics, per_user = evaluate_examples(
        model, examples, dataset.n_items, neural=True, ks=ranking["ks"],
        batch_size=ranking["eval_batch_size"], repeat_policy=ranking["repeat_policy"],
        diagnostics=False, score_batch=score_batch,
    )
    if not per_user[TARGET_KEYS].equals(keys):
        raise ValueError(f"{tag} {variant}: evaluation changed the test cohort")
    output = tables / "per_user" / f"{variant}.csv"
    _write_per_user(output, per_user)
    run_config = deep_merge(config, {"experiment": {"run": {
        "scenario": preset, "seed": seed, "variant": variant, "parameters": params,
    }}})
    write_run_result(
        run_config, dataset="synthetic_e3", model="sasrec", preset=preset, split="test",
        seed=seed, metrics=metrics, n_params=model.n_parameters, runtime_sec=fit_seconds,
        extra={**dataset.metadata, "runtime": runtime, "per_user": str(output),
               "feature_variant": variant, "n_train_examples": len(train.dataset),
               "n_val_examples": len(val.dataset), "item_reference": str(reference)},
        write_csv=False,
    )
    _write_per_user(summary, pd.DataFrame([{
        "scenario": preset, "seed": seed, "variant": variant, "n_test_users": len(per_user),
        "fit_sec": fit_seconds, **metrics,
    }]))
    LOGGER.info("E3 %s %s: NDCG@10=%.5f", tag, variant, metrics["ndcg@10"])


def report(tables: Path, cells: list[tuple[str, int]], variants: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for preset, seed in cells:
        reference = e2_tables(preset, seed)
        item = pd.read_csv(reference / "sasrec.csv").query("history_length == 100")
        if len(item) != 1:
            raise ValueError(f"Missing E2 item-only baseline for {preset} {seed}")
        rows.append(item.drop(columns=["model", "history_length", "evaluation_sec"]).assign(
            scenario=preset, seed=seed, variant="items"
        ))
        for variant in variants:
            row = pd.read_csv(tables / f"{preset}_s{seed}" / f"{variant}.csv")
            if len(row) != 1 or row[["scenario", "seed", "variant"]].iloc[0].tolist() != [
                preset, seed, variant
            ] or row["n_test_users"].iat[0] != item["n_test_users"].iat[0]:
                raise ValueError(f"Invalid E3 result for {preset} {seed} {variant}")
            rows.append(row)
    by_seed = pd.concat(rows, ignore_index=True)
    quality = by_seed.pivot(index=["scenario", "seed"], columns="variant", values="ndcg@10")
    deltas = pd.DataFrame({
        variant: quality[variant if variant != "gaps_vs_shuffle" else "gaps"] - quality[previous]
        for variant, previous in COMPARISONS.items()
    })
    summary = by_seed.groupby(["scenario", "variant"])["ndcg@10"].agg(["mean", "std", "size"])
    _write_per_user(tables / "runs_by_seed.csv", by_seed)
    _write_per_user(tables / "ndcg_summary.csv", summary.reset_index())
    _write_per_user(tables / "paired_deltas.csv", deltas.reset_index())

    labels = ["Действия", "Интервалы", "Абсолютное время", "Перемешанные интервалы", "Δt vs контроль"]
    scenarios_in_report = list(dict.fromkeys(preset for preset, _ in cells))
    fig, axes = plt.subplots(1, len(scenarios_in_report), squeeze=False, figsize=(11, 4),
                             layout="constrained")
    for preset, axis in zip(scenarios_in_report, axes[0], strict=True):
        frame = deltas.loc[preset]
        positions = np.arange(len(labels))
        axis.axvline(0, color="#64748b")
        for idx, column in enumerate(frame):
            axis.scatter(frame[column], np.full(len(frame), idx), color="#317584", alpha=0.35)
        axis.scatter(frame.mean(), positions, color="#173c4a", marker="D", label="Среднее")
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.set(title=preset, xlabel="Парная разница NDCG@10")
        axis.legend()
        axis.grid(axis="x", alpha=0.2)
    fig.savefig(tables / "feature_deltas.png", dpi=170)
    plt.close(fig)
    (tables / "README.md").write_text(
        "# E3. Абляция признаков событий\n\n"
        f"Готово {len(by_seed)} оценок SASRec на одинаковых целях внутри каждого seed.\n\n"
        "Каждая разница на графике показывает прибавку к предыдущему набору признаков. "
        "Контроль сравнивает перемешанные интервалы с моделью на действиях, "
        "а последняя строка сопоставляет настоящие интервалы с перемешанными.\n\n"
        "![Парные различия по seed](feature_deltas.png)\n\n"
        "[Сводка](ndcg_summary.csv) · [Результаты по seed](runs_by_seed.csv) · "
        "[Парные разницы](paired_deltas.csv)\n", encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="append", default=[])
    parser.add_argument("--worker", nargs=3, metavar=("PRESET", "SEED", "VARIANT"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    config = load_config(CONFIG)
    exp = config["experiment"]
    configure_logging(str(config["logging"]["level"]))
    tables = resolve_path(config["paths"]["tables"])
    cells = list(product(exp["presets"], exp["seeds"]))
    variants = exp["variants"]
    if args.worker:
        preset, seed_text, variant = args.worker
        seed = int(seed_text)
        if (preset, seed) not in cells or variant not in variants:
            parser.error("Unknown E3 condition")
        run_variant(config, preset, seed, variant)
        return
    if args.report_only:
        report(tables, cells, variants)
        return
    if not args.gpu or len(args.gpu) != len(set(args.gpu)):
        parser.error("Supply at least one distinct --gpu")
    for preset, seed in cells:
        if not (e2_tables(preset, seed) / "per_user/sasrec/length_100.csv").is_file():
            raise FileNotFoundError(f"Missing item-only E2 reference for {preset} {seed}")
    jobs = [(preset, seed, variant) for variant in variants for preset, seed in cells]
    LOGGER.info("E3 matrix: %d new fits and %d reused item-only evaluations", len(jobs), len(cells))

    def lane(gpu: str, conditions: list[tuple[str, int, str]]) -> list[str]:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        failed = []
        for preset, seed, variant in conditions:
            directory = tables / f"{preset}_s{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f"{variant}.log").open("a", encoding="utf-8") as log:
                finished = subprocess.run(
                    [sys.executable, "-m", "experiments.e3_features", "--worker",
                     preset, str(seed), variant], env=env, stdout=log, stderr=subprocess.STDOUT,
                    check=False,
                )
            if finished.returncode:
                failed.append(f"{preset}_s{seed}/{variant}")
                LOGGER.error("Failed: %s", failed[-1])
        return failed

    with ThreadPoolExecutor(max_workers=len(args.gpu)) as pool:
        running = [pool.submit(lane, gpu, jobs[i::len(args.gpu)]) for i, gpu in enumerate(args.gpu)]
        failed = [name for task in running for name in task.result()]
    if failed:
        raise SystemExit(f"{len(failed)} E3 conditions failed: {', '.join(failed)}")
    report(tables, cells, variants)


if __name__ == "__main__":
    main()
