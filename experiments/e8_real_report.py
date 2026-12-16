"""Export anonymized E8 cohort keys and summarize the five-seed real benchmark."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.e6_transfer import KEYS, estimate, interval
from experiments.e8_control import REAL, cohorts
from experiments.e4_real import dataset_config, prepare
from src.common.config import load_config

SEEDS = (42, 43, 44, 45, 46)
MODELS = ("mostpop", "decaypop", "itemknn", "markov", "gru4rec", "sasrec",
          "mamba4rec", "prediction_switch", "prediction_switch_no_feedback")
POLICIES = ("next", "fixed", "updated")


def export(output):
    output.mkdir(parents=True, exist_ok=True)
    salt = np.random.default_rng().bytes(32)
    base = load_config("configs/experiments/e8_control.yaml")
    for name in REAL:
        config = dataset_config(base, name)
        for seed in SEEDS:
            dataset = prepare(config, seed, include_events=True)
            _, tests = cohorts(config, dataset)
            users = dataset.events.drop_duplicates("user_idx").set_index("user_idx")["user_id"]
            activity = dataset.train.groupby("user_idx").size()
            for policy, examples in tests.items():
                rows = [
                    (ex.user_idx, ex.target_timestamp, ex.target_item_idx,
                     hashlib.blake2b(str(users.at[ex.user_idx]).encode(), key=salt,
                                     digest_size=16).hexdigest(),
                     ex.target_item_idx in ex.history_item_idx, ex.target_position,
                     ex.target_timestamp - ex.history_end_timestamp, ex.history_length,
                     int(activity.at[ex.user_idx]))
                    for ex in examples
                ]
                pd.DataFrame(rows, columns=[*KEYS, "bootstrap_user", "target_seen",
                                            "target_position", "gap_seconds", "history_length",
                                            "train_activity"]).to_csv(
                    output / f"{name}_{seed}_{policy}.csv", index=False)


def summarize(source, metadata, output):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1808)
    runs, pairs = [], []
    for name in REAL:
        blocks = {policy: [] for policy in POLICIES}
        for seed in SEEDS:
            frames = {policy: pd.read_csv(metadata / f"{name}_{seed}_{policy}.csv")
                      for policy in POLICIES}
            for model in MODELS:
                path, = (source / "confirm" / name / model).glob(f"s{seed}_*/*/result.json")
                result = json.loads(path.read_text())
                for policy, frame in frames.items():
                    scores = pd.read_csv(path.with_name(f"{policy}.csv"))
                    if not frame[KEYS].equals(scores[KEYS]) or scores.duplicated(KEYS).any():
                        raise ValueError(f"Unmatched test targets in {path} ({policy})")
                    value = scores["ndcg@10"].mean()
                    np.testing.assert_allclose(value, result["tests"][policy]["ndcg@10"], atol=1e-12)
                    frame[model] = scores["ndcg@10"]
                    runs.append(dict(dataset=name, seed=seed, model=model, policy=policy,
                                     ndcg10=value, n_targets=len(scores),
                                     repeat_rate=frame["target_seen"].mean(),
                                     median_gap_seconds=frame["gap_seconds"].median(),
                                     best_epoch=result.get("best_epoch"),
                                     epochs_completed=result.get("epochs_completed"),
                                     stopped_early=result.get("stopped_early"),
                                     val_ndcg10=result["validation"]["ndcg@10"],
                                     max_epoch_val_ndcg10=result.get("max_epoch_val_ndcg10"),
                                     lr=result["lr"], dropout=result["parameters"].get("dropout")))
            for policy, frame in frames.items():
                blocks[policy].append(frame)
        for policy, sample in blocks.items():
            values, draws = estimate(sample, list(MODELS), 2000, rng)
            for i, j in combinations(range(len(MODELS)), 2):
                low, high = interval(draws[:, j] - draws[:, i])
                pairs.append(dict(dataset=name, policy=policy, model=MODELS[j],
                                  reference=MODELS[i], delta=values[j]-values[i], low=low, high=high))
        for fixed, updated in zip(blocks["fixed"], blocks["updated"], strict=True):
            if not fixed[[*KEYS, "target_position"]].equals(updated[[*KEYS, "target_position"]]):
                raise ValueError(f"{name}: history comparison changed the target")
        deltas = [
            fixed[["bootstrap_user"]].join(updated[list(MODELS)] - fixed[list(MODELS)])
            for fixed, updated in zip(blocks["fixed"], blocks["updated"], strict=True)
        ]
        values, draws = estimate(deltas, list(MODELS), 2000, rng)
        for i, model in enumerate(MODELS):
            low, high = interval(draws[:, i])
            pairs.append(dict(dataset=name, policy="updated_minus_fixed", model=model,
                              reference=model, delta=values[i], low=low, high=high))
    runs = pd.DataFrame(runs)
    runs.to_csv(output / "by_seed.csv", index=False)
    runs.groupby(["dataset", "model", "policy"])["ndcg10"].agg(
        mean="mean", sd="std", seeds="count",
    ).reset_index().to_csv(output / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(output / "paired.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.source is None:
        export(args.metadata)
    elif args.out is None:
        parser.error("--out is required with --source")
    else:
        summarize(args.source, args.metadata, args.out)


if __name__ == "__main__":
    main()
