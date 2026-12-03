"""Build benchmark tables and the NDCG heatmap from completed E1 runs."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from src.common.config import get_in, load_config
from src.common.paths import resolve_path
from src.evaluation.stats import summarize, wilcoxon_test

from experiments.e1_data import scenarios

USER_METRICS = ("mrr", "top1_accuracy")
PAIR_KEYS = ["user_id", "target_timestamp", "target_item_idx"]


def _user_ci(samples: list[np.ndarray], n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boot = np.zeros(n_boot)
    for users in samples:
        for start in range(0, n_boot, 64):
            end = min(start + 64, n_boot)
            indices = rng.integers(len(users), size=(end - start, len(users)))
            boot[start:end] += users[indices].mean(axis=1) / len(samples)
    lower, upper = np.quantile(boot, [0.025, 0.975])
    return float(lower), float(upper)


def _heatmap(frame: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if frame.empty:
        return
    matrix = frame.pivot(index="model", columns="scenario", values="mean")
    preferred = [name for name in ("easy", "normal", "hard") if name in matrix.columns]
    matrix = matrix.reindex(columns=[*preferred, *matrix.columns.difference(preferred)])
    fig, axis = plt.subplots(figsize=(max(6, len(matrix.columns) * 1.4), 4.8), layout="constrained")
    pixels = axis.imshow(matrix, aspect="auto", cmap="Blues", vmin=0)
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=25, ha="right")
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    axis.set_title("E1 · mean NDCG@10 across seeds")
    for (row, column), value in np.ndenumerate(matrix.to_numpy()):
        if np.isfinite(value):
            color = "white" if pixels.norm(value) > 0.55 else "#172b4d"
            axis.text(column, row, f"{value:.3f}", ha="center", va="center", color=color)
    fig.colorbar(pixels, ax=axis, label="NDCG@10")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def report(
    config: dict,
    runs: Path,
    tables: Path,
    output: Path,
    *,
    partial: bool,
    n_boot: int,
    seeds: list[int] | None = None,
) -> tuple[int, int]:
    experiment = config["experiment"]
    specifications = {scenario.name: scenario.synthetic for scenario in scenarios(config)}
    expected = set(
        itertools.product(
            specifications,
            experiment["models"],
            experiment["seeds"] if seeds is None else seeds,
        )
    )
    results = {}
    for path in sorted(runs.rglob("synthetic__*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        identity = (run["preset"], run["model"], run["seed"])
        if identity not in expected or run.get("split") != "test":
            continue
        actual = run["config"]["experiment"]
        if any(actual.get(key) != experiment[key] for key in experiment):
            continue
        parameters = actual.get("run", {})
        if parameters.get("protocol_version") != 2 or parameters.get("max_examples") is not None:
            continue
        if parameters["synthetic"] != specifications[run["preset"]] or any(
            run["config"][key] != config[key] for key in ("data", "dataset")
        ):
            continue
        if run["extra"]["split_protocol"] != "gts":
            raise ValueError(f"Expected GTS in {path}")
        if identity in results:
            raise ValueError(
                f"Multiple runs for {identity}; use separate directories per benchmark"
            )
        user_path = tables / path.parent.relative_to(runs) / run["extra"]["per_user"]
        per_user = pd.read_csv(user_path).set_index(PAIR_KEYS).sort_index()
        if not per_user.index.is_unique or len(per_user) != run["metrics"]["n_test_users"]:
            raise ValueError(f"Inconsistent test users in {user_path}")
        results[identity] = (run, per_user)
    missing = expected - results.keys()
    if not results or (missing and not partial):
        raise ValueError(
            f"Found {len(results)}/{len(expected)} runs. Missing: {sorted(missing)[:10]}"
        )

    raw, summaries, comparisons, coverage = [], [], [], {}
    grouped: dict[tuple[str, str], list[tuple[dict, pd.DataFrame]]] = {}
    for (scenario, model, seed), (run, per_user) in sorted(results.items()):
        extra = run["extra"]
        raw.append(
            {
                "scenario": scenario,
                "model": model,
                "seed": seed,
                "run_id": run["run_id"],
                "device": extra["runtime"]["device"],
                "n_params": run["n_params"],
                "validation_metric": extra["search"]["metric"],
                "validation_score": extra["search"]["best_value"],
                **run["metrics"],
            }
        )
        coverage[scenario, seed] = {
            "scenario": scenario,
            "seed": seed,
            **extra["boundaries"],
            **parameters_for_run(run),
            **{
                name: extra[name]
                for name in ("n_items", "n_train_users", "n_val_users", "n_test_users")
            },
        }
        grouped.setdefault((scenario, model), []).append((run, per_user))

    for (scenario, model), group in grouped.items():
        metrics = sorted(set.intersection(*(set(run["metrics"]) for run, _ in group)))
        for metric in metrics:
            values = [run["metrics"][metric] for run, _ in group]
            point = summarize(values, n_boot=n_boot)
            ci_unit = "seed"
            if metric in USER_METRICS or metric.startswith(("ndcg@", "recall@")):
                lower, upper = _user_ci(
                    [frame[metric].to_numpy(dtype=float) for _, frame in group], n_boot, 42
                )
                point.update(ci_lower=lower, ci_upper=upper)
                ci_unit = "user_within_seed"
            summaries.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "metric": metric,
                    "ci_unit": ci_unit,
                    **point,
                }
            )

        if model == "mostpop":
            continue
        differences = []
        for run, per_user in group:
            baseline = results.get((scenario, "mostpop", run["seed"]))
            if baseline is None:
                continue
            reference = baseline[1]
            if not per_user.index.equals(reference.index):
                raise ValueError(
                    f"E1 models disagree on test examples for {scenario}, seed={run['seed']}"
                )
            differences.append((per_user["ndcg@10"] - reference["ndcg@10"]).to_numpy())
        if differences:
            stacked = np.concatenate(differences)
            test = wilcoxon_test(stacked, np.zeros_like(stacked))
            low, high = _user_ci(differences, n_boot, 42)
            comparisons.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "reference": "mostpop",
                    "metric": "ndcg@10",
                    "n_seeds": len(differences),
                    "n_pairs": test.n_pairs,
                    "mean_delta": float(np.mean([values.mean() for values in differences])),
                    "ci_lower": low,
                    "ci_upper": high,
                    "wilcoxon_p": test.p_value,
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summaries).rename(columns={"n": "n_seeds"})
    pd.DataFrame(raw).to_csv(output / "runs_by_seed.csv", index=False)
    pd.DataFrame(coverage.values()).to_csv(output / "coverage.csv", index=False)
    summary.to_csv(output / "benchmark.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired_vs_mostpop.csv", index=False)
    _heatmap(summary.loc[summary["metric"] == "ndcg@10"], output / "ndcg_at_10.png")
    return len(results), len(expected)


def parameters_for_run(run: dict) -> dict:
    parameters = run["config"]["experiment"]["run"]["synthetic"]
    return {
        name: parameters[name] for name in ("noise", "p_stay", "distinguishability", "n_sequences")
    }


def compare_validation_cutoffs(reference: Path, alternate: Path) -> None:
    keys = ["scenario", "seed"]
    bounds = [*keys, "t_train_end", "t_val_end"]
    before = pd.read_csv(reference / "coverage.csv")[bounds]
    after = pd.read_csv(alternate / "coverage.csv")[bounds]
    common = before.merge(after, on=keys, suffixes=("_reference", "_alternate"), validate="1:1")
    if len(common) != len(after) or not common["t_train_end_reference"].equals(
        common["t_train_end_alternate"]
    ):
        raise ValueError(
            "Both comparisons must use the same train cutoff for each scenario and seed"
        )
    if (common["t_val_end_reference"] == common["t_val_end_alternate"]).any():
        raise ValueError("The validation cutoff must change for each compared scenario and seed")
    metrics = [*keys, "model", "ndcg@10", "n_test_users"]
    first = pd.read_csv(reference / "runs_by_seed.csv")[metrics]
    second = pd.read_csv(alternate / "runs_by_seed.csv")[metrics]
    joined = first.merge(
        second, on=[*keys, "model"], suffixes=("_reference", "_alternate"), validate="1:1"
    )
    if len(joined) != len(second):
        raise ValueError("Missing reference runs for the validation cutoff comparison")
    joined = joined.merge(common, on=keys, validate="m:1")
    joined["ndcg_at_10_delta"] = joined["ndcg@10_alternate"] - joined["ndcg@10_reference"]
    joined.to_csv(alternate / "validation_cutoff_comparison.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/e1_synthetic.yaml")
    parser.add_argument("--runs-dir")
    parser.add_argument("--tables-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--seeds", nargs="+", type=int, help="limit the report to these seeds")
    parser.add_argument(
        "--compare-to", help="reference report directory for a val cutoff comparison"
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    config = load_config(args.config, args.set)
    if args.seeds and not set(args.seeds).issubset(config["experiment"]["seeds"]):
        parser.error("--seeds must be a subset of the configured seeds")
    runs = resolve_path(args.runs_dir or get_in(config, "paths.runs"))
    tables = resolve_path(args.tables_dir or get_in(config, "paths.tables"))
    output = resolve_path(args.output_dir) if args.output_dir else tables / "e1_benchmark"
    found, expected = report(
        config, runs, tables, output, partial=args.allow_partial, n_boot=args.bootstrap, seeds=args.seeds
    )
    if args.compare_to:
        compare_validation_cutoffs(resolve_path(args.compare_to), output)
    print(f"E1 benchmark: {found}/{expected} runs; {output}")


if __name__ == "__main__":
    main()
