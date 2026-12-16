"""Audit the E8 generator with exact item-only filtering at known horizons."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loaders.common import write_json
from src.synthetic.generator import generate_synthetic

PREFIX = 50
HORIZONS = (1, 10, 50)
SEEDS = (142, 143, 144, 145, 146)


def filtered(initial, transition, emissions, histories):
    posterior = np.broadcast_to(initial, (len(histories), len(initial))).copy()
    for position, items in enumerate(histories.T):
        if position:
            posterior = posterior @ transition
        posterior *= emissions[:, items].T
        posterior /= posterior.sum(axis=1, keepdims=True)
    return posterior


def check_filter():
    initial = np.array([0.6, 0.4])
    transition = np.array([[0.8, 0.2], [0.3, 0.7]])
    emissions = np.array([[0.45, 0.55], [0.1, 0.9]])
    history = np.array([[1, 0, 1]])
    brute = np.zeros(2)
    for states in product(range(2), repeat=3):
        mass = initial[states[0]]
        for i, state in enumerate(states):
            mass *= emissions[state, history[0, i]]
            if i:
                mass *= transition[states[i - 1], state]
        brute[states[-1]] += mass
    np.testing.assert_allclose(filtered(initial, transition, emissions, history)[0], brute / brute.sum())


def ndcg(scores, targets):
    scores = np.round(scores, 12)
    target_score = scores[np.arange(len(targets)), targets, None]
    ids = np.arange(scores.shape[1])
    rank = 1 + np.sum((scores > target_score) | ((scores == target_score) & (ids < targets[:, None])), axis=1)
    return np.where(rank <= 10, 1 / np.log2(rank + 1), 0.0)


def audit(seed, noise, persistence, separation, n_sequences):
    data = generate_synthetic(
        {
            "preset": "e8_oracle",
            "n_sequences": n_sequences,
            "seq_len_min": PREFIX + max(HORIZONS),
            "seq_len_max": PREFIX + max(HORIZONS),
            "catalog_size": 1000,
            "n_states": 4,
            "popularity_alpha": 0.8,
            "distinguishability": separation,
            "noise": noise,
            "p_stay": persistence,
            "balanced_popularity": True,
            "action_separation": 0.0,
            "action_types": ["view", "click", "purchase"],
            "tau_means": [1800] * 4,
        },
        seed=seed,
    )
    params = data.params["process"]
    population = np.asarray(params["popularity"])
    transition = np.asarray(params["A"])
    clean_emissions = np.asarray(params["B"])
    np.testing.assert_allclose(clean_emissions.mean(axis=0), population, atol=2e-12)
    emission = (1 - noise) * clean_emissions + noise * population
    truth = data.ground_truth
    items = truth["item_id"].str.removeprefix("item").astype(int).to_numpy().reshape(n_sequences, -1)
    posterior = filtered(np.asarray(params["initial_state_probs"]), transition, emission, items[:, :PREFIX])
    rows = []
    for horizon in HORIZONS:
        targets = items[:, PREFIX + horizon - 1]
        scores = posterior @ np.linalg.matrix_power(transition, horizon) @ emission
        reference = ndcg(np.broadcast_to(population, scores.shape), targets)
        oracle = ndcg(scores, targets)
        if separation == 0:
            np.testing.assert_allclose(oracle, reference)
        rows.append({
            "seed": seed, "noise": noise, "p_stay": persistence, "distinguishability": separation,
            "horizon": horizon, "n_targets": len(targets),
            "noise_observed": float(truth["is_noise"].mean()),
            "switch_rate": float(truth.loc[truth["position"] > 0, "is_change_point"].mean()),
            "effective_tv": (1 - noise) * params["b_mean_pairwise_tv"],
            "empirical_item_tv": float(0.5 * np.abs(np.bincount(items.ravel(), minlength=len(population))
                               / items.size - population).sum()),
            "oracle_ndcg10": float(oracle.mean()), "population_ndcg10": float(reference.mean()),
            "delta_ndcg10": float((oracle - reference).mean()),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/e8_oracle"))
    parser.add_argument("--sequences", type=int, default=1024)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    check_filter()
    cells = [*product((0.02, 0.25), (0.82, 0.97), (0.25, 0.9)), (0.25, 0.82, 0.0)]
    rows = [row for seed in SEEDS for cell in cells for row in audit(seed, *cell, args.sequences)]
    pd.DataFrame(rows).to_csv(args.out / "by_seed.csv", index=False)
    write_json(args.out / "checks.json", {
        "filter_matches_enumeration": True, "population_invariant": True,
        "null_matches_population": True, "n_cells": len(cells), "seeds": SEEDS,
        "prefix": PREFIX, "horizons": HORIZONS,
    })


if __name__ == "__main__":
    main()
