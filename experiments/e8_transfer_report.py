"""Estimate E8 rank transfer and synthetic effects from paired test records."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from experiments.e8_audit import BALANCED, CLASSIC, NEURAL, REAL, SWITCH, SYNTHETIC

KEYS = ["user_id", "target_timestamp", "target_item_idx"]
MODELS = CLASSIC + NEURAL


def scores(root, metadata, dataset, models, *, stratum=None, matched=None):
    for seed in range(42, 47) if dataset in REAL else range(142, 147):
        frames = []
        for model in models:
            paths = list((root / "confirm" / dataset / model).glob(f"s{seed}_*/*/next.csv"))
            if not paths:
                return
            path, = paths
            if matched is not None and model == SWITCH[1]:
                full_path, = (root / "confirm" / dataset / SWITCH[0]).glob(f"s{seed}_*/*/result.json")
                alternate = list((matched / "confirm" / dataset / model).glob(f"s{seed}_*/*/next.csv"))
                if alternate:
                    path, = alternate
                fields = ("epochs", "lr", "parameters")
                full = json.loads(full_path.read_text())
                ablation = json.loads(path.with_name("result.json").read_text())
                left, right = [{key: row[key] for key in fields} for row in (full, ablation)]
                left["parameters"].pop("prediction_feedback", None)
                right["parameters"].pop("prediction_feedback", None)
                if left != right:
                    return
            frames.append(pd.read_csv(path))
        targets = frames[0][KEYS]
        if targets.duplicated().any() or any(not targets.equals(frame[KEYS]) for frame in frames):
            raise ValueError(f"{dataset} seed {seed}: mismatched targets")
        if dataset in REAL:
            cohort = pd.read_csv(metadata / f"{dataset}_{seed}_next.csv")
            if not targets.equals(cohort[KEYS]):
                raise ValueError(f"{dataset} seed {seed}: mismatched user map")
            users = cohort["bootstrap_user"]
        else:
            users = str(seed) + ":" + targets["user_id"].astype(str)
        values = np.column_stack([frame["ndcg@10"] for frame in frames])
        if stratum is not None:
            column, upper = stratum
            if column not in cohort:
                return
            if column == "target_seen":
                mask = cohort[column].eq(upper).to_numpy()
            else:
                threshold = 20 if column == "history_length" else cohort[column].median()
                mask = cohort[column].gt(threshold).eq(upper).to_numpy()
            users, values = users[mask], values[mask]
        yield users, values


def bootstrap(blocks, rng, count=2000):
    keys, _ = pd.factorize(pd.concat([users for users, _ in blocks]))
    indices = np.split(keys, np.cumsum([len(users) for users, _ in blocks])[:-1])
    arrays = [values for _, values in blocks]
    point = np.mean([values.mean(axis=0) for values in arrays], axis=0)
    draws = np.empty((count, len(point)))
    for start in range(0, count, 32):
        size = min(count - start, 32)
        weights = rng.poisson(1, (size, keys.max() + 1))
        means = []
        for values, index in zip(arrays, indices, strict=True):
            block = weights[:, index]
            means.append((block @ values) / block.sum(axis=1, keepdims=True))
        draws[start:start + size] = np.mean(means, axis=0)
    return point, draws


def tau(a, b):
    i, j = np.triu_indices(a.shape[-1], 1)
    left = np.sign(a[..., i] - a[..., j])
    right = np.sign(b[..., i] - b[..., j])
    denominator = np.sqrt((left**2).sum(axis=-1) * (right**2).sum(axis=-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (left * right).sum(axis=-1) / denominator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "extra", "metadata", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--matched", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1809)
    domains, effects, lifts, slices, matched_effects = {}, [], [], [], []
    for dataset in (*REAL, *SYNTHETIC, *BALANCED):
        balanced = dataset in BALANCED
        root = args.extra if balanced else args.main
        all_models = ("mostpop", *SWITCH) if balanced else MODELS
        blocks = list(scores(root, args.metadata, dataset, all_models))
        if len(blocks) == 5:
            point, draws = bootstrap(blocks, rng)
            if not balanced:
                domains[dataset] = point, draws
            for index, model in enumerate(all_models):
                delta = draws[:, index] - draws[:, 0]
                relative = delta / draws[:, 0]
                def bounds(values):
                    finite = values[np.isfinite(values)]
                    return np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
                low, high = bounds(delta)
                rlow, rhigh = bounds(relative)
                lifts.append(dict(dataset=dataset, model=model, ndcg10=point[index],
                                  rank=rankdata(-point)[index], lift=point[index]/point[0]-1,
                                  delta=point[index]-point[0], low=low, high=high,
                                  relative_low=rlow, relative_high=rhigh))
        if dataset in REAL:
            for column, upper in [(name, upper) for name in ("target_seen", "history_length", "train_activity")
                                  for upper in (False, True)]:
                sample = list(scores(root, args.metadata, dataset, MODELS, stratum=(column, upper)))
                if len(sample) != 5 or any(not len(values) for _, values in sample):
                    continue
                point, draws = bootstrap(sample, rng)
                for i, model in enumerate(MODELS):
                    low, high = np.nanquantile(draws[:, i] - draws[:, 0], [0.025, 0.975])
                    slices.append(dict(dataset=dataset, model=model, feature=column, upper=upper,
                                       ndcg10=point[i], n_targets=sum(len(v) for _, v in sample),
                                       delta_vs_mostpop=point[i]-point[0], low=low, high=high))
        if args.matched is not None:
            sample = list(scores(root, args.metadata, dataset, SWITCH, matched=args.matched))
            if len(sample) == 5:
                point, draws = bootstrap(sample, rng)
                low, high = np.quantile(draws[:, 0] - draws[:, 1], [0.025, 0.975])
                matched_effects.append(dict(dataset=dataset, delta=point[0]-point[1], low=low, high=high))
        if dataset not in REAL:
            contrasts = [(model, "mostpop") for model in all_models[1:]] + [(SWITCH[0], SWITCH[1])]
            for model, reference in contrasts:
                blocks = list(scores(root, args.metadata, dataset, (model, reference)))
                if len(blocks) != 5:
                    continue
                point, draws = bootstrap(blocks, rng)
                low, high = np.quantile(draws[:, 0] - draws[:, 1], [0.025, 0.975])
                effects.append(dict(dataset=dataset, model=model, reference=reference,
                                    delta=point[0]-point[1], low=low, high=high))
    pairs, interactions = [], []
    for a, b in combinations(domains, 2):
        point_a, draws_a = domains[a]
        point_b, draws_b = domains[b]
        for model, reference in ((SWITCH[0], "mostpop"), (SWITCH[0], "mamba4rec"), SWITCH):
            i, j = MODELS.index(model), MODELS.index(reference)
            delta = (point_a[i] - point_a[j]) - (point_b[i] - point_b[j])
            changes = (draws_a[:, i] - draws_a[:, j]) - (draws_b[:, i] - draws_b[:, j])
            low, high = np.quantile(changes, [0.025, 0.975])
            interactions.append(dict(dataset_a=a, dataset_b=b, model=model,
                                     reference=reference, delta=delta, low=low, high=high))
        for size in (len(MODELS), len(MODELS)-2):
            values = tau(draws_a[:, :size], draws_b[:, :size])
            low, high = np.nanquantile(values, [0.025, 0.975])
            pairs.append(dict(dataset_a=a, dataset_b=b, models=size,
                              tau_b=tau(point_a[:size], point_b[:size]), low=low, high=high))
    pd.DataFrame(pairs).to_csv(args.out / "kendall.csv", index=False)
    pd.DataFrame(lifts).to_csv(args.out / "lift.csv", index=False)
    pd.DataFrame(effects).to_csv(args.out / "synthetic_pairs.csv", index=False)
    slices = pd.DataFrame(slices)
    if not slices.empty:
        slices.loc[slices["feature"].eq("target_seen")].rename(columns={"upper": "target_seen"}).drop(
            columns="feature").to_csv(args.out / "real_repeat_slices.csv", index=False)
    slices.to_csv(args.out / "real_strata.csv", index=False)
    pd.DataFrame(interactions).to_csv(args.out / "domain_interactions.csv", index=False)
    pd.DataFrame(matched_effects, columns=["dataset", "delta", "low", "high"]).to_csv(
        args.out / "matched_feedback.csv", index=False)


if __name__ == "__main__":
    main()
