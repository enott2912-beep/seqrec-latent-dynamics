"""Run the six model families on synthetic presets and persist every result.

The script prepares each synthetic dataset once, then trains one model at a
time. Results are written immediately after each model, so an interrupted run
can be resumed. Use ``--presets``, ``--models``, ``--seeds`` and the budget
flags to control the scope.

Examples::

    python -m experiments.e1_synthetic --config configs/experiments/e1_synthetic.yaml
    python -m experiments.e1_synthetic --presets easy --models gru4rec sasrec
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
from src.common.config import config_hash, deep_merge, get_in, load_config
from src.common.logging import configure_logging, get_logger
from src.common.paths import resolve_path
from src.common.results import write_run_result
from src.common.run import make_run_id
from src.common.seeding import set_seed
from src.data.dataset import make_evaluation_examples
from src.data.preprocess import preprocess_events, reindex_splits
from src.data.schema import sort_events, validate_events
from src.data.splits import (
    global_temporal_split,
    split_boundaries_from_quantiles,
    split_summary,
    train_events,
)
from src.evaluation.efficiency import count_parameters
from src.evaluation.ranking import rank_of_target, top_k_indices
from src.models.gru4rec import GRU4Rec
from src.models.hmm import DiscreteHMM
from src.models.knn import ItemKNN, SessionKNN
from src.models.markov import MarkovChain
from src.models.popularity import DecayPopularity, MostPopularity
from src.models.sasrec import SASRec
from src.synthetic.generator import generate_to_disk
from src.training.loop import TrainingConfig

LOGGER = get_logger("experiments.e1_synthetic")
CLASSIC_MODELS = ("mostpop", "decaypop", "itemknn", "sessionknn", "markov", "hmm")
NEURAL_MODELS = ("gru4rec", "sasrec")


@dataclass(frozen=True)
class PreparedDataset:
    preset: str
    seed: int
    train: pd.DataFrame
    val: pd.DataFrame
    indexed: pd.DataFrame
    examples: list[Any]
    n_items: int
    split_frame: pd.DataFrame
    preprocess_stats: Any
    oov_stats: dict[str, Any]
    boundaries: dict[str, Any]
    item_vocab_size: int
    user_vocab_size: int
    split_protocol: str


def _paths(config: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Path]:
    paths = config.get("paths", {})
    if not isinstance(paths, Mapping):
        paths = {}
    return {
        "runs": resolve_path(args.runs_dir or paths.get("runs", "results/runs")),
        "tables": resolve_path(args.tables_dir or paths.get("tables", "results/tables")),
        "checkpoints": resolve_path(
            args.checkpoint_dir or paths.get("checkpoints", "results/checkpoints")
        ),
    }


def _synthetic_config(preset: str) -> dict[str, Any]:
    return load_config(resolve_path(f"configs/synthetic/{preset}.yaml"))


def _ensure_synthetic(preset: str, seed: int) -> Path:
    config = _synthetic_config(preset)
    output = resolve_path(get_in(config, "synthetic.output_dir", f"data/synthetic/{preset}"))
    events_path = output / f"{preset}__s{seed}__events.csv"
    if not events_path.exists():
        LOGGER.info("Generating synthetic dataset %s seed=%d", preset, seed)
        generate_to_disk(config, seed=seed, output_dir=output)
    if not events_path.exists():
        raise FileNotFoundError(f"Synthetic events were not written: {events_path}")
    return events_path


def per_user_temporal_split(
    events: pd.DataFrame,
    *,
    test_fraction: float = 0.2,
    val_fraction: float = 0.1,
) -> pd.DataFrame:
    if not 0.0 < test_fraction < 1.0 or not 0.0 < val_fraction < 1.0:
        raise ValueError("Split fractions must be in (0, 1)")
    frame = sort_events(validate_events(events))
    frame = frame.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)
    grouped = frame.groupby("user_id", observed=True)
    sizes = grouped["timestamp"].transform("size").to_numpy(dtype=np.int64)
    positions = grouped.cumcount().to_numpy(dtype=np.int64)
    n_test = np.maximum(1, np.rint(sizes * test_fraction).astype(np.int64))
    n_val = np.maximum(1, np.rint(sizes * val_fraction).astype(np.int64))
    n_val = np.minimum(n_val, np.maximum(1, sizes - n_test - 1))
    n_train = sizes - n_test - n_val
    if (n_train < 1).any():
        raise ValueError("Every user needs at least one train event for a per-user split")
    split = np.where(
        positions < n_train,
        "train",
        np.where(positions < n_train + n_val, "val", "test"),
    )
    frame["split"] = pd.Series(split, index=frame.index, dtype="string")
    if any((frame["split"] == name).sum() == 0 for name in ("train", "val", "test")):
        raise ValueError("Per-user temporal split produced an empty split")
    return frame


def prepare_dataset(config: Mapping[str, Any], preset: str, seed: int) -> PreparedDataset:
    events_path = _ensure_synthetic(preset, seed)
    raw = pd.read_csv(events_path)
    clean, preprocess_stats = preprocess_events(raw, config)

    train_quantile = float(get_in(config, "experiment.split.train_quantile", 0.6))
    val_quantile = float(get_in(config, "experiment.split.val_quantile", 0.8))
    gap = int(get_in(config, "experiment.split.gap_seconds", 0))
    train_end, val_end = split_boundaries_from_quantiles(
        clean,
        train_quantile=train_quantile,
        val_quantile=val_quantile,
        gap=gap,
    )
    split_frame = global_temporal_split(
        clean,
        train_end,
        gap,
        val_end,
        require_nonempty=True,
    )
    split_protocol = "gts"
    train_raw = train_events(split_frame)
    indexed, oov_stats, item_vocab, user_vocab = reindex_splits(split_frame, train_raw, config)
    examples = make_evaluation_examples(
        indexed,
        config,
        target_split="test",
        history_splits=("train", "gap", "val"),
    )
    boundaries: dict[str, Any] = {
        "protocol": split_protocol,
        "t_train_end": train_end,
        "t_val_end": val_end,
        "gap_seconds": gap,
    }

    if not examples:
        LOGGER.warning(
            "GTS produced no test examples for preset=%s; falling back to per-user split",
            preset,
        )
        split_protocol = "per_user_temporal_fallback"
        split_frame = per_user_temporal_split(clean)
        train_raw = train_events(split_frame)
        indexed, oov_stats, item_vocab, user_vocab = reindex_splits(split_frame, train_raw, config)
        examples = make_evaluation_examples(
            indexed,
            config,
            target_split="test",
            history_splits=("train", "gap", "val"),
        )
        boundaries = {"protocol": split_protocol, "test_fraction": 0.2, "val_fraction": 0.1}

    if not examples:
        raise RuntimeError(f"No evaluation examples for preset={preset} seed={seed}")
    train = indexed.loc[indexed["split"] == "train"].reset_index(drop=True)
    val = indexed.loc[indexed["split"] == "val"].reset_index(drop=True)

    return PreparedDataset(
        preset=preset,
        seed=seed,
        train=train,
        val=val,
        indexed=indexed,
        examples=examples,
        n_items=len(item_vocab),
        split_frame=split_frame,
        preprocess_stats=preprocess_stats,
        oov_stats=oov_stats,
        boundaries=boundaries,
        item_vocab_size=len(item_vocab),
        user_vocab_size=len(user_vocab),
        split_protocol=split_protocol,
    )


def _classic_params(config: Mapping[str, Any], model_name: str) -> dict[str, Any]:
    raw = get_in(config, f"experiment.classic.{model_name}", {}) or {}
    return dict(raw)


def _neural_params(
    config: Mapping[str, Any], model_name: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    architecture = dict(get_in(config, f"experiment.neural.{model_name}", {}) or {})
    training = dict(get_in(config, "experiment.neural.training", {}) or {})
    return architecture, training


def _run_config(
    config: Mapping[str, Any],
    *,
    preset: str,
    seed: int,
    model_name: str,
    model_params: Mapping[str, Any],
) -> dict[str, Any]:
    return deep_merge(
        config,
        {
            "experiment": {
                "run": {
                    "preset": preset,
                    "seed": int(seed),
                    "model": model_name,
                    "model_params": dict(model_params),
                }
            }
        },
    )


def _build_classic(
    model_name: str,
    n_items: int,
    config: Mapping[str, Any],
    preset: str,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    params = _classic_params(config, model_name)
    if model_name == "hmm":
        states = dict(params.pop("n_states_by_preset", {}) or {})
        params["n_states"] = int(states.get(preset, 4))
        params["seed"] = int(seed)
        return DiscreteHMM(n_items=n_items, **params), params
    if model_name == "mostpop":
        return MostPopularity(n_items=n_items, **params), params
    if model_name == "decaypop":
        return DecayPopularity(n_items=n_items, **params), params
    if model_name == "itemknn":
        return ItemKNN(n_items=n_items, **params), params
    if model_name == "sessionknn":
        return SessionKNN(n_items=n_items, **params), params
    if model_name == "markov":
        return MarkovChain(n_items=n_items, **params), params
    raise ValueError(f"Unknown classic model: {model_name}")


def _build_neural(
    model_name: str,
    n_items: int,
    config: Mapping[str, Any],
    preset: str,
    seed: int,
    run_id: str,
    checkpoints_root: Path,
    tables_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    architecture, training = _neural_params(config, model_name)
    training.update(
        {
            "seed": int(seed),
            "device": "auto",
            "checkpoint_dir": checkpoints_root / "e1" / preset / model_name / run_id,
            "checkpoint_name": "model.pt",
            "log_path": tables_dir / "e1_logs" / f"{run_id}.csv",
        }
    )
    training_config = TrainingConfig.from_mapping(training)
    if model_name == "gru4rec":
        model = GRU4Rec(n_items=n_items, training_config=training_config, **architecture)
    elif model_name == "sasrec":
        model = SASRec(n_items=n_items, training_config=training_config, **architecture)
    else:
        raise ValueError(f"Unknown neural model: {model_name}")
    params = dict(architecture)
    params["training"] = {
        key: value for key, value in training.items() if key not in {"checkpoint_dir", "log_path"}
    }
    return model, params


def _peak_memory_mb() -> float:
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", info.rss)
    return float(peak / (1024.0 * 1024.0))


def _gpu_peak_memory_mb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    peak = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return peak if peak > 0.0 else None


def _score_batch(model: Any, histories: Sequence[Sequence[int]], neural: bool) -> np.ndarray:
    if neural:
        return np.asarray(model.predict_scores_batch(histories), dtype=float)
    return np.stack(
        [np.asarray(model.predict_scores(history), dtype=float) for history in histories]
    )


def evaluate_examples(
    model: Any,
    examples: Sequence[Any],
    n_items: int,
    *,
    neural: bool,
    ks: Sequence[int],
    batch_size: int,
) -> tuple[dict[str, float], pd.DataFrame]:
    histories = [example.history_item_idx for example in examples]
    targets = np.asarray([example.target_item_idx for example in examples], dtype=np.int64)
    user_ids = np.asarray([example.user_idx for example in examples], dtype=np.int64)
    ranks = np.empty(len(examples), dtype=np.int64)
    recommended: dict[int, set[int]] = {int(k): set() for k in ks}

    for start in range(0, len(examples), batch_size):
        stop = min(start + batch_size, len(examples))
        scores = _score_batch(model, histories[start:stop], neural)
        for offset, row in enumerate(scores):
            target = int(targets[start + offset])
            ranks[start + offset] = rank_of_target(row, target)
            for k in recommended:
                recommended[k].update(int(item) for item in top_k_indices(row, k))

    rank_values = ranks.astype(float)
    metrics: dict[str, float] = {
        "mrr": float(np.mean(1.0 / rank_values)),
        "top1_accuracy": float(np.mean(ranks == 1)),
        "mean_rank": float(np.mean(rank_values)),
        "median_rank": float(np.median(rank_values)),
        "n_users": float(len(examples)),
    }
    for k in recommended:
        hits = ranks <= k
        metrics[f"recall@{k}"] = float(np.mean(hits))
        metrics[f"ndcg@{k}"] = float(np.mean(np.where(hits, 1.0 / np.log2(rank_values + 1.0), 0.0)))
        metrics[f"coverage@{k}"] = float(len(recommended[k]) / n_items)

    per_user = pd.DataFrame(
        {
            "user_id": user_ids,
            "target_item_idx": targets,
            "rank": ranks,
            "reciprocal_rank": 1.0 / rank_values,
            "top1": (ranks == 1).astype(float),
        }
    )
    for k in recommended:
        per_user[f"recall@{k}"] = (ranks <= k).astype(float)
        per_user[f"ndcg@{k}"] = np.where(
            ranks <= k,
            1.0 / np.log2(rank_values + 1.0),
            0.0,
        )
    return metrics, per_user


def _extra_payload(
    dataset: PreparedDataset,
    *,
    model_params: Mapping[str, Any],
    model: Any,
    peak_cpu_mb: float,
    peak_gpu_mb: float | None,
) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "preprocess": dataset.preprocess_stats.as_dict(),
        "split": split_summary(dataset.split_frame),
        "oov": {name: report.as_dict() for name, report in dataset.oov_stats.items()},
        "boundaries": dataset.boundaries,
        "split_protocol": dataset.split_protocol,
        "dataset": {
            "n_train_events": len(dataset.train),
            "n_val_events": len(dataset.val),
            "n_test_examples": len(dataset.examples),
            "n_items": int(dataset.n_items),
            "item_vocab_size": int(dataset.item_vocab_size),
            "user_vocab_size": int(dataset.user_vocab_size),
        },
        "model_params": dict(model_params),
        "peak_cpu_mb": float(peak_cpu_mb),
        "peak_gpu_mb": None if peak_gpu_mb is None else float(peak_gpu_mb),
    }
    history = getattr(model, "training_history_", None)
    if history is not None:
        extra["training"] = {
            "records": history.as_rows(),
            "best_epoch": history.best_epoch,
            "best_val_loss": history.best_val_loss,
            "stopped_early": history.stopped_early,
            "restored_best": history.restored_best,
            "checkpoint_path": (
                str(history.checkpoint_path) if history.checkpoint_path is not None else None
            ),
        }
    return extra


def _append_summary(path: Path, row: Mapping[str, Any]) -> None:
    frame = pd.DataFrame([dict(row)])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        existing = pd.read_csv(path)
        combined = pd.concat([existing, frame], ignore_index=True)
        combined = combined.drop_duplicates(subset=["run_id"], keep="last")
    else:
        combined = frame
    combined.to_csv(path, index=False, lineterminator="\n")


def _append_failure(path: Path, row: Mapping[str, Any]) -> None:
    frame = pd.DataFrame([dict(row)])
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists() or path.stat().st_size == 0
    frame.to_csv(path, mode="a", header=header, index=False, lineterminator="\n")


def run_one(
    config: Mapping[str, Any],
    dataset: PreparedDataset,
    *,
    model_name: str,
    seed: int,
    paths: Mapping[str, Path],
    epochs: int | None,
    hmm_iter: int | None,
    max_examples: int | None,
    resume: bool,
) -> dict[str, Any]:
    neural = model_name in NEURAL_MODELS
    if model_name in CLASSIC_MODELS:
        _, model_params = _build_classic(model_name, dataset.n_items, config, dataset.preset, seed)
    elif neural:
        architecture, training = _neural_params(config, model_name)
        model_params = dict(architecture)
        model_params["training"] = {
            key: value
            for key, value in training.items()
            if key not in {"checkpoint_dir", "log_path"}
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

    if model_name == "hmm" and hmm_iter is not None:
        model_params["n_iter"] = int(hmm_iter)
    if neural and epochs is not None:
        model_params["training"] = {**model_params["training"], "epochs": int(epochs)}

    run_config = _run_config(
        config,
        preset=dataset.preset,
        seed=seed,
        model_name=model_name,
        model_params=model_params,
    )
    full_hash = config_hash(run_config)
    run_id = make_run_id(
        "synthetic",
        model_name,
        dataset.preset,
        seed,
        full_hash,
        hash_length=int(get_in(config, "results.hash_length", 8)),
    )
    json_path = paths["runs"] / f"{run_id}.json"
    if resume and json_path.exists():
        LOGGER.info("Skipping existing run %s", run_id)
        return {"run_id": run_id, "status": "skipped", "model": model_name}

    if model_name in CLASSIC_MODELS:
        model, _ = _build_classic(model_name, dataset.n_items, config, dataset.preset, seed)
        if model_name == "hmm" and hmm_iter is not None:
            model.params["n_iter"] = int(hmm_iter)
    else:
        model, _ = _build_neural(
            model_name,
            dataset.n_items,
            config,
            dataset.preset,
            seed,
            run_id,
            paths["checkpoints"],
            paths["tables"],
        )
        if epochs is not None:
            model.training_config = TrainingConfig.from_mapping(
                {**model.training_config.as_dict(), "epochs": int(epochs)}
            )

    examples = list(dataset.examples)
    if max_examples is not None:
        examples = examples[: int(max_examples)]
    ks = tuple(int(k) for k in get_in(config, "experiment.ranking.ks", [10, 100]))
    batch_size = int(get_in(config, "experiment.ranking.eval_batch_size", 512))

    set_seed(seed, check_hash_seed=False)
    if neural:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass

    started = time.perf_counter()
    LOGGER.info(
        "Training %s on %s seed=%d (%d items)", model_name, dataset.preset, seed, dataset.n_items
    )
    if neural:
        val = dataset.val if len(dataset.val) > 0 else None
        model.fit(dataset.train, val=val, n_items=dataset.n_items)
    else:
        model.fit(dataset.train, n_items=dataset.n_items)
    train_runtime = time.perf_counter() - started

    metrics, per_user = evaluate_examples(
        model,
        examples,
        dataset.n_items,
        neural=neural,
        ks=ks,
        batch_size=batch_size,
    )
    runtime = time.perf_counter() - started
    peak_cpu = _peak_memory_mb()
    peak_gpu = _gpu_peak_memory_mb()
    n_params = count_parameters(model)
    extra = _extra_payload(
        dataset,
        model_params=model_params,
        model=model,
        peak_cpu_mb=peak_cpu,
        peak_gpu_mb=peak_gpu,
    )
    extra["train_runtime_sec"] = float(train_runtime)
    extra["eval_runtime_sec"] = float(runtime - train_runtime)
    extra["evaluated_examples"] = len(examples)

    per_user_path = paths["tables"] / "e1_per_user" / f"{run_id}.csv"
    per_user_path.parent.mkdir(parents=True, exist_ok=True)
    per_user.to_csv(per_user_path, index=False, lineterminator="\n")

    artifacts = write_run_result(
        run_config,
        dataset="synthetic",
        model=model_name,
        preset=dataset.preset,
        split="test",
        metrics=metrics,
        seed=seed,
        run_id=run_id,
        runtime_sec=runtime,
        peak_mem_mb=max(peak_cpu, peak_gpu or 0.0),
        n_params=n_params,
        extra=extra,
        runs_dir=paths["runs"],
    )
    summary = {
        "run_id": run_id,
        "preset": dataset.preset,
        "model": model_name,
        "seed": int(seed),
        "split_protocol": dataset.split_protocol,
        "n_users": metrics["n_users"],
        "recall@10": metrics.get("recall@10"),
        "ndcg@10": metrics.get("ndcg@10"),
        "recall@100": metrics.get("recall@100"),
        "ndcg@100": metrics.get("ndcg@100"),
        "mrr": metrics["mrr"],
        "top1_accuracy": metrics["top1_accuracy"],
        "runtime_sec": runtime,
        "peak_mem_mb": max(peak_cpu, peak_gpu or 0.0),
        "n_params": n_params,
        "json_path": str(artifacts.json_path),
        "per_user_path": str(per_user_path),
    }
    _append_summary(paths["tables"] / "e1_synthetic.csv", summary)
    LOGGER.info(
        "%s %s seed=%d: recall@10=%.4f ndcg@10=%.4f mrr=%.4f (%.1fs)",
        dataset.preset,
        model_name,
        seed,
        metrics.get("recall@10", float("nan")),
        metrics.get("ndcg@10", float("nan")),
        metrics["mrr"],
        runtime,
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/e1_synthetic.yaml")
    parser.add_argument("--presets", nargs="*", default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--hmm-iter", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--tables-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    configure_logging(str(get_in(config, "logging.level", "INFO")))
    paths = _paths(config, args)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    presets = args.presets or list(get_in(config, "experiment.presets", ["easy"]))
    models = args.models or list(
        get_in(config, "experiment.models", list(CLASSIC_MODELS) + list(NEURAL_MODELS))
    )
    seeds = args.seeds or [int(value) for value in get_in(config, "experiment.seeds", [42])]

    LOGGER.info(
        "E1 scope: presets=%s models=%s seeds=%s",
        presets,
        models,
        seeds,
    )
    failures: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    for preset in presets:
        for seed in seeds:
            dataset = prepare_dataset(config, preset, seed)
            LOGGER.info(
                "Prepared %s seed=%d: train=%d val=%d test_examples=%d items=%d",
                preset,
                seed,
                len(dataset.train),
                len(dataset.val),
                len(dataset.examples),
                dataset.n_items,
            )
            for model_name in models:
                try:
                    summary = run_one(
                        config,
                        dataset,
                        model_name=model_name,
                        seed=seed,
                        paths=paths,
                        epochs=args.epochs,
                        hmm_iter=args.hmm_iter,
                        max_examples=args.max_examples,
                        resume=args.resume,
                    )
                    completed.append(summary)
                except Exception as exc:
                    LOGGER.exception("Run failed: %s %s seed=%d", preset, model_name, seed)
                    failure = {
                        "preset": preset,
                        "model": model_name,
                        "seed": int(seed),
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                    failures.append(failure)
                    _append_failure(paths["tables"] / "e1_failures.csv", failure)

    if failures:
        print(f"Completed runs: {len(completed)}; failures: {len(failures)}")
        for failure in failures:
            print(
                f"FAILED {failure['preset']} {failure['model']} "
                f"s{failure['seed']}: {failure['error']}"
            )
        return 1
    print(f"All {len(completed)} runs finished.")
    if completed:
        print(json.dumps(completed[-1], ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
