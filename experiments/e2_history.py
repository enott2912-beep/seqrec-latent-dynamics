"""Measure the effect of inference history length on a fixed test cohort."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
from src.common.config import deep_merge, load_config
from src.common.logging import configure_logging, get_logger
from src.common.paths import resolve_path
from src.common.results import write_run_result
from src.evaluation.efficiency import count_parameters
from src.evaluation.states import evaluate_states

from experiments.e1_data import prepare_dataset, scenarios
from experiments.e1_synthetic import (
    CLASSIC_MODELS,
    _build_neural,
    _torch_runtime,
    _write_per_user,
    evaluate_examples,
)

LOGGER = get_logger("experiments.e2_history")
TARGET_KEYS = ["user_id", "target_timestamp", "target_item_idx"]


def build_report(tables: Path, models: list[str], lengths: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summaries = [pd.read_csv(tables / f"{model}.csv") for model in models]
    for model, summary in zip(models, summaries, strict=True):
        if summary.empty or summary["history_length"].tolist() != lengths:
            raise ValueError(f"Incomplete or inconsistent history sweep for {model}")
    combined = pd.concat(summaries, ignore_index=True)
    mostpop = pd.read_csv(tables / "mostpop.csv")
    figure, (ranking, states) = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    for model, summary in zip(models, summaries, strict=True):
        ranking.plot(summary["history_length"], summary["ndcg@10"], marker="o", label=model)
    ranking.axhline(mostpop["ndcg@10"].iat[0], linestyle="--", color="#64748b", label="MostPop")
    ranking.set_ylabel("NDCG@10")
    ranking.legend()
    hmm = combined.loc[combined["model"] == "hmm"]
    states.plot(hmm["history_length"], hmm["state_ari"], color="#317584", marker="o")
    states.set_ylabel("ARI · HMM")
    coverage = pd.read_csv(tables / "history_coverage.csv")
    positions = [
        f"{cap}\n{fraction:.0%}"
        for cap, fraction in zip(coverage["history_length"], coverage["at_least_limit"], strict=True)
    ]
    for axis in (ranking, states):
        axis.set_xscale("log")
        axis.set_xticks(lengths, positions)
        axis.set_xlabel("Лимит истории и доля пользователей с такой длиной")
        axis.grid(alpha=0.25)
    figure.suptitle("E2 · Длина истории на фиксированных тестовых целях")
    figure.savefig(tables / "history_length.png", dpi=170)
    plt.close(figure)
    _write_per_user(tables / "history_length.csv", pd.concat([mostpop, combined], ignore_index=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/e2_history_pilot.yaml")
    parser.add_argument("--set", action="append", default=[])
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--model", choices=("hmm", "sasrec"))
    commands.add_argument("--prepare-only", action="store_true")
    commands.add_argument("--report", action="store_true")
    parser.add_argument("--mostpop-per-user", type=Path)
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    experiment = config["experiment"]
    lengths = experiment["history_lengths"]
    if lengths != sorted(set(lengths)) or not lengths or lengths[0] < 1:
        parser.error("history_lengths must contain unique positive limits in ascending order")
    if lengths[-1] != config["dataset"]["max_history_len"]:
        parser.error("The dataset history limit must equal the largest evaluation limit")
    if experiment["neural"]["sasrec"]["max_seq_len"] < lengths[-1]:
        parser.error("SASRec context must cover the largest evaluation limit")

    tables = resolve_path(config["paths"]["tables"])
    if args.report:
        build_report(tables, experiment["models"], lengths)
        return
    if args.prepare_only and args.mostpop_per_user is None:
        parser.error("--prepare-only requires an E1 MostPop per-user reference")
    if experiment["ranking"]["repeat_policy"] != "allow":
        parser.error("The fixed MostPop baseline requires repeat_policy=allow")
    configure_logging(str(config["logging"]["level"]))
    (scenario,) = scenarios(config)
    (seed,) = experiment["seeds"]
    dataset = prepare_dataset(config, scenario, seed)
    examples = dataset.test_examples
    keys = pd.DataFrame(
        [(item.user_idx, item.target_timestamp, item.target_item_idx) for item in examples],
        columns=TARGET_KEYS,
    )
    if args.prepare_only:
        reference = pd.read_csv(args.mostpop_per_user)
        if not reference[TARGET_KEYS].equals(keys):
            raise ValueError("E2 test targets differ from the E1 baseline")
        coverage = pd.Series([item.history_length for item in examples])
        _write_per_user(tables / "targets.csv", keys)
        _write_per_user(
            tables / "history_coverage.csv",
            pd.DataFrame(
                [
                    {
                        "history_length": length,
                        "mean_available": coverage.clip(upper=length).mean(),
                        "at_least_limit": coverage.ge(length).mean(),
                        "n_test_users": len(examples),
                    }
                    for length in lengths
                ]
            ),
        )
        _write_per_user(
            tables / "mostpop.csv",
            pd.DataFrame(
                [
                    {
                        "model": "mostpop",
                        "ndcg@10": reference["ndcg@10"].mean(),
                        "recall@10": reference["recall@10"].mean(),
                        "n_test_users": len(examples),
                    }
                ]
            ),
        )
        LOGGER.info("Verified %d E2 test targets against E1 MostPop", len(examples))
        return

    if not pd.read_csv(tables / "targets.csv").equals(keys):
        raise ValueError("Test targets differ from the prepared E2 cohort")
    name = args.model
    reservation = tables / f"{name}.external"
    if reservation.is_file():
        LOGGER.info("Waiting for the externally scheduled %s result", name)
        while reservation.is_file():
            if (tables / f"{name}.csv").is_file():
                LOGGER.info("External %s result is ready", name)
                return
            time.sleep(20)
        if (tables / f"{name}.csv").is_file():
            return
        LOGGER.info("External reservation released. Resuming %s locally", name)
    neural = name == "sasrec"
    LOGGER.info("E2 %s seed=%d: %s, %d test users", scenario.name, seed, name, len(examples))
    if neural:
        training = {
            **experiment["neural"]["training"],
            "seed": seed,
            "checkpoint_dir": resolve_path(config["paths"]["checkpoints"]) / name,
            "log_path": tables / "training_sasrec.csv",
        }
        runtime = _torch_runtime(training)
        model = _build_neural(name, dataset.n_items, experiment["neural"][name], training)
    else:
        runtime = {"device": "cpu"}
        model = CLASSIC_MODELS[name](
            n_items=dataset.n_items, **{**experiment["classic"][name], "seed": seed}
        )
    LOGGER.info("Fitting %s once on %s (%s)", name, runtime["device"], runtime.get("gpu", "CPU"))
    began = time.perf_counter()
    if neural:
        model.fit(dataset.train, val=dataset.val, n_items=dataset.n_items)
    else:
        model.fit(dataset.train, n_items=dataset.n_items)
    fit_seconds = time.perf_counter() - began
    LOGGER.info("Fitted %s in %.1f seconds", name, fit_seconds)

    ranking = experiment["ranking"]
    summary = []
    for length in lengths:
        started = time.perf_counter()
        limited = [
            replace(example, history_item_idx=example.history_item_idx[-length:])
            for example in examples
        ]
        metrics, users = evaluate_examples(
            model,
            limited,
            dataset.n_items,
            neural=neural,
            ks=ranking["ks"],
            batch_size=ranking["eval_batch_size"],
            repeat_policy=ranking["repeat_policy"],
            diagnostics=False,
        )
        if not users[TARGET_KEYS].equals(keys):
            raise ValueError(f"{name} L={length} changed the evaluation cohort")
        users["history_length"] = [example.history_length for example in limited]
        if name == "hmm":
            true_states = dataset.history_states["state_id"].tolist()
            predicted = [model.predict_state(example.history_item_idx) for example in limited]
            states = evaluate_states(true_states, predicted)
            metrics.update(state_ari=states.ari, state_nmi=states.nmi)
            users["true_state"] = true_states
            users["predicted_state"] = predicted
        metrics.update(n_test_users=len(users), evaluation_sec=time.perf_counter() - started)
        per_user = Path("per_user") / name / f"length_{length}.csv"
        _write_per_user(tables / per_user, users)
        run_config = deep_merge(config, {"experiment": {"evaluation_history_length": length}})
        write_run_result(
            run_config,
            dataset="synthetic_e2",
            model=name,
            preset=scenario.name,
            split="test",
            seed=seed,
            metrics=metrics,
            n_params=count_parameters(model),
            runtime_sec=metrics["evaluation_sec"],
            extra={
                **dataset.metadata,
                "fit_sec_shared": fit_seconds,
                "per_user": str(per_user),
                "runtime": runtime,
            },
            write_csv=False,
        )
        summary.append({"model": name, "history_length": length, **metrics})
        LOGGER.info("%s L=%d test NDCG@10=%.5f", name, length, metrics["ndcg@10"])
    _write_per_user(tables / f"{name}.csv", pd.DataFrame(summary))


if __name__ == "__main__":
    main()
