"""Reevaluate matched real and synthetic cohorts with a causal validation protocol."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
from time import perf_counter

from experiments.e1_data import prepare_dataset, scenarios
from experiments.e1_synthetic import CLASSIC_MODELS, _write_per_user, evaluate_examples
from experiments.e4_real import FEATURE_MODELS, dataset_config, neural_builder, prepare
from src.common.config import config_hash, load_config
from src.common.logging import configure_logging
from src.data.loaders.common import write_json
from src.data.dataset import assert_no_future_in_history, make_evaluation_examples

MODELS = ("prediction_switch", "prediction_switch_no_feedback", "gru4rec", "sasrec", "mamba4rec", *FEATURE_MODELS)
REAL = ("mbd", "retailrocket", "yambda")
BALANCED = ("e8_signal", "e8_null")
ABSOLUTE_TIME = "sasrec_absolute_time"


def cohorts(config, dataset):
    assert dataset.events is not None
    options = dict(include_history_features=True)
    validation = make_evaluation_examples(
        dataset.events, config, target_split="val",
        history_splits=("train", "gap"), targets="first", **options,
    )
    near = make_evaluation_examples(dataset.events, config, targets="first", **options)
    updated = make_evaluation_examples(
        dataset.events, config, history_splits=("train", "gap", "val", "test"),
        targets="last", **options,
    )
    key = lambda x: (x.user_idx, x.target_timestamp, x.target_position, x.target_item_idx)
    lookup = {key(example): example for example in updated}
    fixed = dataset.test_examples
    paired = [lookup[key(example)] for example in fixed]
    for group in (validation, near, fixed, paired):
        if not group:
            raise ValueError("Empty evaluation cohort")
        assert_no_future_in_history(group)
    return validation, {"next": near, "fixed": fixed, "updated": paired}


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    config = load_config(args.config)
    if args.dataset in REAL:
        config = dataset_config(config, args.dataset)
    if args.history is not None:
        config["dataset"]["max_history_len"] = args.history
    if args.dataset in REAL:
        dataset = prepare(config, args.seed, include_events=True)
    else:
        scenario, = scenarios(config, [args.dataset])
        dataset = prepare_dataset(
            config, scenario, args.seed, include_events=True, include_history_features=True,
        )
    validation, tests = cohorts(config, dataset)
    experiment = config["experiment"]
    neural = args.model not in CLASSIC_MODELS
    parameters = dict(experiment["neural" if neural else "classic"].get(args.model, {}))
    if args.model in (*FEATURE_MODELS, ABSOLUTE_TIME):
        parameters = dict(experiment["neural"]["sasrec"])
    if args.model == "mamba4rec":
        parameters = dict(experiment["mamba4rec"])
    if args.model == "hmm":
        parameters["seed"] = args.seed
    if neural:
        parameters["dropout"] = args.dropout
        if args.history is not None:
            parameters["max_seq_len"] = args.history
    spec = {
        "dataset": args.dataset, "model": args.model, "seed": args.seed, "epochs": args.epochs,
        "lr": args.lr, "parameters": parameters, "device": args.device,
        "validation_only": args.validation_only,
        "config_hash": config_hash(config),
    }
    folder = Path(args.out) / f"{args.dataset}__{args.model}__s{args.seed}__{config_hash(spec)[:10]}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").is_file():
        return
    write_json(folder / "spec.json", spec)

    def evaluate(model, examples):
        return evaluate_examples(
            model, examples, dataset.n_items, neural=neural, ks=(10,),
            repeat_policy="allow", batch_size=128, diagnostics=False,
            score_batch=getattr(model, "predict_examples_batch", None),
        )

    began = perf_counter()
    if neural:
        from src.common.seeding import set_seed
        set_seed(args.seed, check_hash_seed=False)
        training = {
            **experiment["neural"]["training"], "seed": args.seed, "device": args.device,
            "epochs": args.epochs, "lr": args.lr, "min_delta": 0.0005, "patience": 10,
            "checkpoint_dir": folder, "log_path": folder / "epochs.csv",
        }
        model = neural_builder(args.model, dataset.n_items, parameters, training)
        model.fit(
            dataset.train, val=dataset.val, n_items=dataset.n_items,
            validation_score=lambda: evaluate(model, validation)[0]["ndcg@10"],
            resume_validation_training=True,
        )
    else:
        model = CLASSIC_MODELS[args.model](n_items=dataset.n_items, **parameters)
        model.fit(dataset.train, n_items=dataset.n_items)

    fit_sec = perf_counter() - began
    val, _ = evaluate(model, validation)
    result = {**spec, "validation": val, "fit_sec": fit_sec, "tests": {}}
    if neural:
        history = model.training_history_
        best_score = max(record.val_score for record in history.records)
        result.update(
            best_epoch=history.best_epoch, epochs_completed=len(history.records),
            stopped_early=history.stopped_early,
            max_epoch_val_ndcg10=best_score,
        )
    if not args.validation_only:
        for name, examples in tests.items():
            metrics, rows = evaluate(model, examples)
            result["tests"][name] = {"n_targets": len(examples), **metrics}
            _write_per_user(folder / f"{name}.csv", rows)
        if args.dataset not in REAL and args.model == "hmm":
            from src.evaluation.states import evaluate_states

            predicted = [model.predict_state(example.history_item_idx) for example in tests["fixed"]]
            result["fixed_history_states"] = evaluate_states(dataset.history_states["state_id"], predicted).as_dict()
        if args.dataset not in REAL and args.model.startswith("prediction_switch"):
            from experiments.e8_dynamics import evaluate_dynamics
            result["dynamics"] = evaluate_dynamics(model, dataset, config, args.seed, args.device)
    write_json(folder / "result.json", result)
    print(folder, result["validation"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/e8_control.yaml")
    parser.add_argument("--out", default="results/e8_control")
    parser.add_argument("--dataset", required=True, choices=(*REAL, "easy", "normal", "hard", *BALANCED))
    parser.add_argument("--model", required=True, choices=(*MODELS, ABSOLUTE_TIME, *CLASSIC_MODELS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--history", type=int, choices=(5, 10, 20, 50, 100))
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    configure_logging("INFO")
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    job = config_hash(vars(args))
    with (output / f".{job}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == "__main__":
    main()
