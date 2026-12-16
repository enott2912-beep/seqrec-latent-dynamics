"""Tune E1 models on validation and benchmark each selected model on test."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd
import psutil
from src.common.config import config_hash, deep_merge, get_in, load_config
from src.common.logging import configure_logging, get_logger
from src.common.paths import resolve_path
from src.common.results import write_run_result
from src.common.run import make_run_id, package_versions
from src.data.dataset import NextItemExample
from src.evaluation.efficiency import count_parameters
from src.evaluation.ranking import mask_history_scores, top_k_indices
from src.evaluation.states import evaluate_states
from src.models.hmm import DiscreteHMM
from src.models.knn import ItemKNN, SessionKNN
from src.models.markov import MarkovChain
from src.models.popularity import DecayPopularity, MostPopularity
from src.training.search import hyperparameter_search

from experiments.e1_data import PreparedDataset, prepare_dataset, scenarios

LOGGER = get_logger("experiments.e1_synthetic")
CLASSIC_MODELS = {
    "mostpop": MostPopularity,
    "decaypop": DecayPopularity,
    "itemknn": ItemKNN,
    "sessionknn": SessionKNN,
    "markov": MarkovChain,
    "hmm": DiscreteHMM,
}
NEURAL_MODELS = ("gru4rec", "sasrec", "prediction_switch", "prediction_switch_no_feedback")


def evaluate_examples(
    model: Any,
    examples: Sequence[NextItemExample],
    n_items: int,
    *,
    neural: bool,
    ks: Sequence[int],
    batch_size: int,
    repeat_policy: str,
    diagnostics: bool,
    score_batch: Callable[[Sequence[NextItemExample]], np.ndarray] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    histories = [example.history_item_idx for example in examples]
    targets = np.asarray([example.target_item_idx for example in examples], dtype=np.int64)
    ranks = np.empty(len(examples), dtype=np.int64)
    recommended: dict[int, set[int]] = {k: set() for k in ks}
    durations = []
    item_ids = np.arange(n_items)

    for start in range(0, len(examples), batch_size):
        chunk = histories[start : start + batch_size]
        began = time.perf_counter()
        if score_batch is not None:
            rows = score_batch(examples[start : start + len(chunk)])
        elif neural:
            rows = model.predict_scores_batch(chunk)
        else:
            rows = [model.predict_scores(history) for history in chunk]
        durations.append(1000 * (time.perf_counter() - began) / len(chunk))
        for index, scores in enumerate(rows, start):
            target = targets[index]
            row = mask_history_scores(scores, histories[index], repeat_policy=repeat_policy)
            score = row[target]
            ranks[index] = (
                1 + np.count_nonzero((row > score) | ((row == score) & (item_ids < target)))
                if np.isfinite(score)
                else n_items + 1
            )
            if diagnostics:
                top = top_k_indices(row, max(ks))
                top = top[np.isfinite(row[top])]
                for k, seen in recommended.items():
                    seen.update(top[:k].tolist())

    reciprocal_ranks = np.divide(1.0, ranks, where=ranks <= n_items, out=np.zeros(len(ranks)))
    per_user = pd.DataFrame(
        {
            "user_id": [example.user_idx for example in examples],
            "target_timestamp": [example.target_timestamp for example in examples],
            "target_item_idx": targets,
            "rank": ranks,
            "mrr": reciprocal_ranks,
            "top1_accuracy": ranks == 1,
        }
    )
    metrics = {"mrr": float(reciprocal_ranks.mean()), "top1_accuracy": float((ranks == 1).mean())}
    for k in ks:
        hits = ranks <= min(k, n_items)
        per_user[f"recall@{k}"] = hits
        per_user[f"ndcg@{k}"] = np.where(hits, 1.0 / np.log2(ranks + 1), 0.0)
        metrics[f"recall@{k}"] = float(hits.mean())
        metrics[f"ndcg@{k}"] = float(per_user[f"ndcg@{k}"].mean())
        if diagnostics:
            metrics[f"coverage@{k}"] = len(recommended[k]) / n_items
    if diagnostics:
        for percentile in (50, 95):
            metrics[f"batched_inference_ms_per_example_p{percentile}"] = float(
                np.percentile(durations, percentile)
            )
    return metrics, per_user


def _torch_runtime(training: Mapping[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from src.training.loop import TrainingConfig

    device = TrainingConfig.from_mapping(training).resolved_device()
    runtime: dict[str, Any] = {"device": device.type, "torch": torch.__version__}
    if device.type == "cuda":
        runtime["gpu"] = torch.cuda.get_device_name()
        runtime["cuda"] = torch.version.cuda
    return runtime


def _build_neural(name: str, n_items: int, params: dict[str, Any], training: dict[str, Any]) -> Any:
    from src.models.gru4rec import GRU4Rec
    from src.models.mamba4rec import Mamba4Rec
    from src.models.prediction_switch import PredictionSwitch
    from src.models.sasrec import SASRec
    from src.training.loop import TrainingConfig

    constructors = {
        "gru4rec": GRU4Rec,
        "sasrec": SASRec,
        "mamba4rec": Mamba4Rec,
        "prediction_switch": PredictionSwitch,
        "prediction_switch_no_feedback": PredictionSwitch,
    }
    constructor = constructors[name]
    if name == "prediction_switch_no_feedback":
        params = {**params, "prediction_feedback": False}
    return constructor(
        n_items=n_items, training_config=TrainingConfig.from_mapping(training), **params
    )


def _write_per_user(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        frame.to_csv(temporary, index=False, lineterminator="\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_one(
    config: Mapping[str, Any],
    dataset: PreparedDataset,
    *,
    model_name: str,
    seed: int,
    paths: Mapping[str, Path],
    max_examples: int | None,
    resume: bool,
    domain: str | None = None,
    neural_builder: Callable[..., Any] = _build_neural,
    write_csv: bool = True,
) -> str:
    data_name = dataset.scenario.name if domain is not None else "synthetic"
    experiment = config["experiment"]
    neural = model_name in experiment["neural"] and model_name != "training"
    groups = experiment["neural" if neural else "classic"]
    base_params = dict(groups.get(model_name, {}))
    training = {**groups["training"], "seed": seed} if neural else {}
    runtime = _torch_runtime(training) if neural else {"device": "cpu"}
    if neural:
        training["device"] = runtime["device"]
    elif model_name == "hmm":
        base_params["seed"] = seed

    run_config = deep_merge(
        config,
        {
            "experiment": {
                "run": {
                    "protocol_version": 2,
                    "preset": dataset.scenario.name,
                    "synthetic": dataset.scenario.synthetic,
                    "seed": seed,
                    "model": model_name,
                    "max_examples": max_examples,
                    "device": runtime["device"],
                }
            }
        },
    )
    run_id = make_run_id(data_name, model_name, dataset.scenario.name, seed, config_hash(run_config))
    records = paths["runs"]
    tables = paths["tables"]
    stage = "e4" if domain is not None else "e1"
    per_user_path = tables / f"{stage}_per_user" / f"{run_id}.csv"
    run_path = records / f"{run_id}.json"
    if resume and per_user_path.is_file() and run_path.is_file():
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        checkpoint = get_in(previous, "extra.training.checkpoint_path")
        if not neural or (checkpoint and (paths["checkpoints"] / checkpoint).is_file()):
            LOGGER.info("Skipping completed run %s", run_id)
            return run_id

    ranking = experiment["ranking"]
    ks = tuple(sorted(set(ranking["ks"])))
    evaluate = dict(
        n_items=dataset.n_items,
        neural=neural,
        ks=ks,
        batch_size=int(ranking["eval_batch_size"]),
        repeat_policy=ranking["repeat_policy"],
    )
    search = experiment["search"]
    metric = search["metric"]
    best_score = -np.inf
    best_model = None
    best_trial = 0
    trial_number = 0
    train_sec = 0.0
    candidate_fit_sec = 0.0
    LOGGER.info("%s: tuning %s on %s", run_id, metric, runtime["device"])
    began = time.perf_counter()

    def build(params: dict[str, Any]) -> Any:
        nonlocal trial_number
        trial_number += 1
        merged = {**base_params, **params}
        if not neural:
            return CLASSIC_MODELS[model_name](n_items=dataset.n_items, **merged)
        checkpoint = paths["checkpoints"] / run_id / f"trial_{trial_number:02d}"
        train_cfg = {
            **training,
            "checkpoint_dir": checkpoint,
            "log_path": tables / f"{stage}_logs" / run_id / f"trial_{trial_number:02d}.csv",
        }
        return neural_builder(model_name, dataset.n_items, merged, train_cfg)

    def validate(model: Any) -> float:
        nonlocal best_model, best_score, best_trial, train_sec, candidate_fit_sec
        started = time.perf_counter()
        if neural:
            model.fit(dataset.train, val=dataset.val, n_items=dataset.n_items)
        else:
            model.fit(dataset.train, n_items=dataset.n_items)
        fit_sec = time.perf_counter() - started
        candidate_fit_sec += fit_sec
        metrics, _ = evaluate_examples(
            model, dataset.val_examples, diagnostics=False, **evaluate,
            score_batch=getattr(model, "predict_examples_batch", None),
        )
        score = metrics[metric]
        if score > best_score:
            best_model, best_score, best_trial, train_sec = model, score, trial_number, fit_sec
        LOGGER.info(
            "%s trial %d: val %s=%.5f (fit %.1fs)", run_id, trial_number, metric, score, fit_sec
        )
        return score

    if runtime["device"] == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()
    search_path = tables / f"{stage}_search" / f"{run_id}.json"
    result = hyperparameter_search(
        build,
        search["grids"].get(model_name, {}),
        validate,
        budget=int(search["max_trials"]),
        seed=seed,
        log_path=search_path,
    )
    if best_model is None or any(trial.status != "ok" for trial in result.trials):
        raise RuntimeError(f"Validation trial failed for {run_id}; see {search_path}")
    search_sec = time.perf_counter() - began

    examples = dataset.test_examples
    if max_examples is not None and max_examples < len(examples):
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(examples), max_examples, replace=False))
        examples = [examples[index] for index in indices]
    started = time.perf_counter()
    metrics, per_user = evaluate_examples(
        best_model, examples, diagnostics=True, **evaluate,
        score_batch=getattr(best_model, "predict_examples_batch", None),
    )
    if model_name == "hmm" and domain is None:
        states = dataset.history_states.set_index("user_idx").loc[per_user["user_id"], "state_id"]
        predicted = [best_model.predict_state(example.history_item_idx) for example in examples]
        state_metrics = evaluate_states(states.tolist(), predicted)
        for name in ("accuracy", "macro_f1", "ari", "nmi"):
            metrics[f"history_state_{name}"] = float(getattr(state_metrics, name))
    test_sec = time.perf_counter() - started
    gpu_mib = None
    if runtime["device"] == "cuda":
        gpu_mib = torch.cuda.max_memory_allocated() / 1024**2
    rss_mib = psutil.Process().memory_info().rss / 1024**2
    metrics.update(
        n_test_users=float(len(examples)),
        n_val_users=float(len(dataset.val_examples)),
        train_sec=train_sec,
        search_sec=search_sec,
        test_sec=test_sec,
        process_rss_mib=rss_mib,
    )
    history = getattr(best_model, "training_history_", None)
    extra = {
        **dataset.metadata,
        **({"domain": domain} if domain is not None else {}),
        "source": os.getenv("SEQREC_SOURCE"),
        "effective_model_params": {**base_params, **(result.best_params or {})},
        "runtime": {**runtime, "packages": package_versions("numpy", "pandas", "scipy", "psutil")},
        "search": {
            "metric": metric,
            "best_value": result.best_value,
            "best_trial": best_trial,
            "n_trials": len(result.trials),
            "candidate_fit_sec": candidate_fit_sec,
        },
        "training": (
            {
                "epochs": len(history.records),
                "best_epoch": history.best_epoch,
                "checkpoint_path": str(history.checkpoint_path.relative_to(paths["checkpoints"])),
                "cuda_peak_allocated_mib": gpu_mib,
            }
            if history is not None
            else None
        ),
        "per_user": str(per_user_path.relative_to(tables)),
    }
    _write_per_user(per_user_path, per_user)
    write_run_result(
        run_config,
        dataset=data_name,
        model=model_name,
        preset=dataset.scenario.name,
        split="test",
        metrics=metrics,
        seed=seed,
        run_id=run_id,
        runtime_sec=search_sec + test_sec,
        peak_mem_mb=gpu_mib,
        n_params=count_parameters(best_model),
        extra=extra,
        runs_dir=records,
        write_csv=write_csv,
    )
    LOGGER.info("%s: test %s=%.5f users=%d", run_id, metric, metrics[metric], len(examples))
    return run_id


def _positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/e1_synthetic.yaml")
    parser.add_argument("--presets", nargs="+")
    parser.add_argument("--models", nargs="+", choices=[*CLASSIC_MODELS, *NEURAL_MODELS])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--epochs", type=_positive)
    parser.add_argument("--hmm-iter", type=_positive)
    parser.add_argument("--max-examples", type=_positive)
    parser.add_argument("--data-dir")
    parser.add_argument("--runs-dir")
    parser.add_argument("--tables-dir")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--scenario", help="select one named preset or factorial cell")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args(argv)
    config = load_config(args.config, args.set)
    experiment = config["experiment"]
    for field in ("device", "epochs"):
        value = getattr(args, field)
        if value is not None:
            experiment["neural"]["training"][field] = value
    if args.hmm_iter is not None:
        experiment["classic"]["hmm"]["n_iter"] = args.hmm_iter
    configure_logging(str(get_in(config, "logging.level", "INFO")))
    paths = {
        "runs": resolve_path(args.runs_dir or config["paths"]["runs"]),
        "tables": resolve_path(args.tables_dir or config["paths"]["tables"]),
        "checkpoints": resolve_path(args.checkpoint_dir or config["paths"]["checkpoints"]),
    }
    data_dir = resolve_path(args.data_dir) if args.data_dir else None
    seeds = args.seeds or experiment["seeds"]
    models = args.models or experiment["models"]
    selected = scenarios(config, args.presets)
    if args.scenario:
        selected = [scenario for scenario in selected if scenario.name == args.scenario]
        if not selected:
            parser.error(f"unknown scenario {args.scenario!r}")
    failures = 0
    run_ids = []
    for scenario in selected:
        for seed in seeds:
            dataset = prepare_dataset(config, scenario, seed, data_dir)
            LOGGER.info(
                "%s seed=%d: %d train users, %d val users, %d test users, %d items",
                scenario.name,
                seed,
                dataset.metadata["n_train_users"],
                len(dataset.val_examples),
                len(dataset.test_examples),
                dataset.n_items,
            )
            if args.prepare_only:
                print(
                    json.dumps({"scenario": scenario.name, "seed": seed, **dataset.metadata}),
                    flush=True,
                )
            else:
                for model_name in models:
                    try:
                        run_id = run_one(
                            config,
                            dataset,
                            model_name=model_name,
                            seed=seed,
                            paths=paths,
                            max_examples=args.max_examples,
                            resume=args.resume,
                        )
                        run_ids.append(run_id)
                    except Exception:
                        failures += 1
                        LOGGER.exception(
                            "%s seed=%d model=%s failed", scenario.name, seed, model_name
                        )
                    gc.collect()
            del dataset
    LOGGER.info("E1: %d completed runs, %d failures", len(run_ids), failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
