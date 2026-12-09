"""Measure ranking transfer between the frozen E1 and E4 benchmarks."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

from experiments.e1_data import Scenario, prepare_dataset
from experiments.e1_synthetic import _write_per_user
from experiments.e4_real import prepare as prepare_real
from src.common.config import load_config
from src.common.logging import configure_logging, get_logger
from src.common.paths import resolve_path

CONFIG = "configs/experiments/e6_transfer.yaml"
KEYS = ["user_id", "target_timestamp", "target_item_idx"]
CLAIMS = [
    ("gru4rec", "mostpop"), ("sasrec", "mostpop"), ("markov", "mostpop"),
    ("gru4rec", "markov"), ("sasrec", "markov"), ("hmm", "gru4rec"), ("hmm", "sasrec"),
]
LOGGER = get_logger("experiments.e6_transfer")


def read_run(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_files(runs: Path, tables: Path, model: str | None = None):
    for path in sorted(runs.glob("*.json")):
        run = read_run(path)
        if model is not None and run["model"] != model:
            continue
        yield run, {
            "dataset": run["preset"] if run["dataset"] == "synthetic" else run["dataset"],
            "seed": run["seed"], "model": run["model"], "run_id": run["run_id"],
            "run_file": path, "per_user_file": tables / run["extra"]["per_user"],
        }


def source_tables(spec: dict) -> pd.DataFrame:
    e1 = resolve_path(spec["e1_tables"])
    syn = pd.read_csv(e1 / "e1_benchmark_3seeds/runs_by_seed.csv").rename(
        columns={"scenario": "dataset"}
    )
    frames = [syn.assign(source="e1", domain="synthetic")]
    keys = ["dataset", "seed", "model"]
    for config_path in [spec["e4_config"], *spec.get("additional_e4_configs", [])]:
        real = load_config(config_path)
        tables = resolve_path(real["paths"]["tables"])
        records = [
            row for _, row in run_files(resolve_path(real["paths"]["runs"]), tables)
        ]
        actual = pd.read_csv(tables / "e4_real.csv").merge(
            pd.DataFrame(records), on=keys, how="left", validate="one_to_one"
        )
        if actual["run_id"].isna().any():
            raise ValueError(f"Missing E4 run records from {config_path}")
        frames.append(actual.assign(source="e4"))
    for config in spec.get("additional_runs", []):
        extra = [
            {
                **row, **run["metrics"], "peak_mem_mb": run["peak_mem_mb"],
                "n_params": run["n_params"],
                "source": "e1" if run["dataset"] == "synthetic" else "e4",
                "domain": run["extra"].get("domain", "synthetic"),
            }
            for run, row in run_files(
                resolve_path(config["runs"]), resolve_path(config["tables"]), config["model"]
            )
        ]
        if extra:
            frames.append(pd.DataFrame(extra))
    data = pd.concat(frames, ignore_index=True)
    expected = data[["dataset", "seed", "model"]]
    if expected.duplicated().any():
        raise ValueError("Duplicate E1 or E4 result")
    return data


def run_paths(row: pd.Series, spec: dict) -> tuple[Path, Path]:
    if pd.notna(row.run_file):
        return row.run_file, row.per_user_file
    (run_path,) = resolve_path(spec["e1_runs"]).glob(f"*/{row.run_id}.json")
    tables = resolve_path(spec["e1_tables"]) / run_path.parent.name
    return run_path, tables / read_run(run_path)["extra"]["per_user"]


def prepare_scores(
    name: str, seed: int, selected: pd.DataFrame, spec: dict
) -> pd.DataFrame:
    real = selected["source"].iat[0] == "e4"
    ids = selected.set_index("model")["run_id"]
    files = selected.set_index("model")

    def paths(model: str) -> tuple[Path, Path]:
        return run_paths(files.loc[model], spec)

    record = read_run(paths("mostpop")[0])
    config = record["config"]
    if real:
        dataset = prepare_real(config, seed, include_events=True)
    else:
        scenario = Scenario(name, config["experiment"]["run"]["synthetic"])
        dataset = prepare_dataset(config, scenario, seed, include_events=True)
    examples = dataset.test_examples
    scores = pd.DataFrame(
        [(x.user_idx, x.target_timestamp, x.target_item_idx, x.history_length) for x in examples],
        columns=[*KEYS, "history_length"],
    )
    if spec.get("repeat_slices", False):
        scores["target_seen"] = [x.target_item_idx in x.history_item_idx for x in examples]
    train_activity = dataset.train.groupby("user_idx").size()
    scores["activity"] = scores["user_id"].map(train_activity)
    if scores["activity"].isna().any():
        raise ValueError(f"{name} {seed}: test user outside training")
    raw_users = dataset.events.drop_duplicates("user_idx").set_index("user_idx")["user_id"]
    scores["bootstrap_user"] = scores["user_id"].map(raw_users)
    if not real:
        scores["bootstrap_user"] = str(seed) + ":" + scores["bootstrap_user"].astype(str)
    scores["seed"] = seed
    for row in selected.itertuples(index=False):
        filename = paths(row.model)[1]
        frame = pd.read_csv(filename)
        if not scores[KEYS].equals(frame[KEYS]) or frame.duplicated(KEYS).any():
            raise ValueError(f"{name} {seed}: mismatched test targets in {filename}")
        scores[row.model] = frame["ndcg@10"]
    means = selected.set_index("model")["ndcg@10"].reindex(ids.index)
    np.testing.assert_allclose(scores[ids.index.tolist()].mean(), means, atol=1e-12)
    return scores


def neural_efficiency(source: pd.DataFrame, spec: dict) -> pd.DataFrame:
    models = {"gru4rec", "sasrec", *(run["model"] for run in spec["additional_runs"])}
    selected = source.loc[
        source["dataset"].isin(spec["datasets"]) & source["seed"].isin(spec["seeds"])
        & source["model"].isin(models)
    ]
    rows = []
    for _, row in selected.iterrows():
        path, _ = run_paths(row, spec)
        run = read_run(path)
        runtime = run["extra"]["runtime"]
        rows.append({
            "dataset": row.dataset, "seed": row.seed, "model": row.model,
            "gpu": runtime.get("gpu"), "device": runtime["device"],
            "source": run["extra"].get("source"), "torch": runtime.get("torch"),
            "n_params": run["n_params"], "peak_mem_mb": run["peak_mem_mb"],
            **{
                name: run["metrics"].get(name) for name in (
                    "ndcg@10", "recall@10", "search_sec", "train_sec", "test_sec",
                    "batched_inference_ms_per_example_p50", "batched_inference_ms_per_example_p95",
                )
            },
        })
    return pd.DataFrame(rows).sort_values(["dataset", "seed", "model"])


def interval(samples: np.ndarray) -> tuple[float, float]:
    finite = samples[np.isfinite(samples)]
    if not len(finite):
        return np.nan, np.nan
    return tuple(np.quantile(finite, [0.025, 0.975]))


def estimate(blocks: list[pd.DataFrame], models: list[str], n_boot: int, rng):
    """Reuse weights for a raw real-world user across overlapping seeds."""
    indices, _ = pd.factorize(pd.concat([block["bootstrap_user"] for block in blocks]))
    counts = np.cumsum([len(block) for block in blocks])
    per_block = np.split(indices, counts[:-1])
    arrays = [block[models].to_numpy() for block in blocks]
    observed = np.mean([array.mean(axis=0) for array in arrays], axis=0)
    draws = np.empty((n_boot, len(models)))
    n_users = int(indices.max()) + 1
    for start in range(0, n_boot, 32):
        weights = rng.poisson(1, (min(32, n_boot - start), n_users))
        means = []
        for array, users in zip(arrays, per_block, strict=True):
            sample = weights[:, users]
            with np.errstate(divide="ignore", invalid="ignore"):
                means.append((sample @ array) / sample.sum(axis=1, keepdims=True))
        draws[start:start + len(weights)] = np.mean(means, axis=0)
    return observed, draws


def lift(scores: np.ndarray) -> np.ndarray:
    baseline = scores[..., :1]
    result = np.full_like(scores, np.nan)
    return np.divide(scores - baseline, baseline, where=baseline > 0, out=result)


def effects(name: str, models: list[str], values: np.ndarray, draws: np.ndarray) -> list[dict]:
    rows = []
    relative = lift(values)
    relative_draws = lift(draws)
    for index, model in enumerate(models):
        low, high = interval(draws[:, index] - draws[:, 0])
        rel_low, rel_high = interval(relative_draws[:, index])
        rows.append({
            "dataset": name, "model": model, "ndcg@10": values[index],
            "delta_vs_mostpop": values[index] - values[0],
            "delta_ci_lower": low, "delta_ci_upper": high,
            "relative_lift": relative[index], "lift_ci_lower": rel_low, "lift_ci_upper": rel_high,
        })
    return rows


def slices(
    name: str, blocks: list[pd.DataFrame], models: list[str], spec: dict, rng
) -> list[dict]:
    split_blocks = {
        "history_1_19": [frame[frame.history_length.between(1, 19)] for frame in blocks],
        "history_20_49": [frame[frame.history_length.between(20, 49)] for frame in blocks],
        "history_50_plus": [frame[frame.history_length.ge(50)] for frame in blocks],
        "activity_at_most_median": [frame[frame.activity.le(frame.activity.median())] for frame in blocks],
        "activity_above_median": [frame[frame.activity.gt(frame.activity.median())] for frame in blocks],
    }
    if spec.get("repeat_slices", False):
        split_blocks["target_seen"] = [frame[frame.target_seen] for frame in blocks]
        split_blocks["target_outside_history"] = [frame[~frame.target_seen] for frame in blocks]
    rows = []
    for label, subset in split_blocks.items():
        eligible = [frame for frame in subset if len(frame) >= spec["min_slice_users"]]
        counts = [len(frame) for frame in subset]
        if len(eligible) == len(blocks):
            values, draws = estimate(eligible, models, spec["n_boot"], rng)
            result = effects(name, models, values, draws)
        else:
            result = [{"dataset": name, "model": model} for model in models]
        rows.extend({
            **row, "slice": label, "min_users_per_seed": min(counts),
            "max_users_per_seed": max(counts), "n_eligible_seeds": len(eligible),
        } for row in result)
    return rows


def analysis(config: dict) -> None:
    spec = config["experiment"]
    source = source_tables(spec)
    tables = resolve_path(config["paths"]["tables"])
    common = spec["common_models"]
    rng = np.random.default_rng(spec["bootstrap_seed"])
    matrices, contrasts, cut_rows, meta = [], [], [], []
    rankings = {}
    for name in spec["datasets"]:
        data = source.loc[source["dataset"].eq(name)]
        is_synthetic = data["source"].iat[0] == "e1"
        models = [*common, "hmm"] if is_synthetic else common
        blocks = []
        for seed in spec["seeds"]:
            selected = data.loc[data.seed.eq(seed) & data.model.isin(models)]
            if set(selected["model"]) != set(models):
                raise ValueError(f"{name} seed {seed}: incomplete model matrix")
            block = prepare_scores(name, seed, selected, spec)
            blocks.append(block)
            meta.append({
                "dataset": name, "seed": seed, "n_users": len(block),
                "median_history": block.history_length.median(),
                "median_training_activity": block.activity.median(),
            })
            LOGGER.info("%s seed=%d: verified %d common test targets", name, seed, len(block))
        values, draws = estimate(blocks, models, spec["n_boot"], rng)
        domain = data["domain"].iat[0]
        rows = effects(name, models, values, draws)
        matrices.extend(dict(row, domain=domain) for row in rows)
        cut_rows.extend(slices(name, blocks, models, spec, rng))
        rankings[name] = values[:len(common)], draws[:, :len(common)]
        for first, second in [*CLAIMS, *spec.get("additional_claims", [])]:
            if first not in models or second not in models:
                contrasts.append(dict(dataset=name, model=first, comparator=second,
                                      status="insufficient_data"))
                continue
            left, right = models.index(first), models.index(second)
            low, high = interval(draws[:, left] - draws[:, right])
            contrasts.append({
                "dataset": name, "model": first, "comparator": second,
                "delta": values[left] - values[right], "ci_lower": low, "ci_upper": high,
                "status": "supported" if low > 0 else (
                    "opposite" if high < 0 else "not_supported"
                ),
            })

    rank_rows = []
    for first, second in combinations(rankings, 2):
        a, a_draw = rankings[first]
        b, b_draw = rankings[second]
        sampled = np.array([
            kendalltau(left, right).statistic for left, right in zip(a_draw, b_draw, strict=True)
        ])
        low, high = interval(sampled)
        rank_rows.append({
            "left": first, "right": second, "tau_b": kendalltau(a, b).statistic,
            "ci_lower": low, "ci_upper": high, "n_models": len(common),
            "n_valid_draws": int(np.isfinite(sampled).sum()),
        })
    syn = [name for name in rankings if name in {"easy", "normal", "hard"}]
    real = [name for name in rankings if name not in syn]
    syn_rank, real_rank = (
        np.mean([rankdata(-rankings[name][0]) for name in names], axis=0)
        for names in (syn, real)
    )
    rank_gap = (
        np.mean([rankdata(-rankings[name][1], axis=1) for name in real], axis=0)
        - np.mean([rankdata(-rankings[name][1], axis=1) for name in syn], axis=0)
    )
    interaction = []
    for index, model in enumerate(common):
        low, high = interval(rank_gap[:, index])
        interaction.append({
            "model": model, "mean_rank_synthetic": syn_rank[index],
            "mean_rank_real": real_rank[index], "real_minus_synthetic": real_rank[index] - syn_rank[index],
            "ci_lower": low, "ci_upper": high,
        })

    matrix = pd.DataFrame(matrices)
    rank_matrix = matrix[matrix.model.isin(common)].copy()
    rank_matrix["rank"] = rank_matrix.groupby("dataset")["ndcg@10"].rank(ascending=False)
    matrix = matrix.merge(rank_matrix[["dataset", "model", "rank"]], how="left")
    claims = pd.DataFrame(contrasts)
    support = claims.groupby(["model", "comparator"])["status"].value_counts().unstack(fill_value=0)
    for filename, frame in {
        "model_matrix": matrix, "kendall": pd.DataFrame(rank_rows),
        "domain_interaction": pd.DataFrame(interaction), "slices": pd.DataFrame(cut_rows),
        "cohorts": pd.DataFrame(meta), "claims_by_dataset": claims,
        "claims_summary": support.reset_index(),
    }.items():
        _write_per_user(tables / f"{filename}.csv", frame)
    if spec.get("additional_runs"):
        _write_per_user(tables / "neural_efficiency_by_seed.csv", neural_efficiency(source, spec))
    LOGGER.info("E6 complete: %d datasets, %d model cells, %d ranking correlations",
                len(rankings), len(matrix), len(rank_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    config = load_config(parser.parse_args().config)
    configure_logging(str(config["logging"]["level"]))
    analysis(config)
