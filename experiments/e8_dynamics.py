"""Measure PredictionSwitch regime recovery and switch discrimination."""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.e1_data import synthetic_files
from experiments.e5_latent import detection
from experiments.e7_diagnostics import dynamics
from src.common.paths import resolve_path
from src.evaluation.states import evaluate_states


def evaluate_dynamics(model, dataset, config, seed, device):
    rng = np.random.default_rng(seed)
    users = np.unique([example.user_idx for example in dataset.test_examples])
    selected = rng.choice(users, min(256, len(users)), replace=False)
    events = dataset.events.loc[dataset.events["user_idx"].isin(selected)]
    _, truth_path = synthetic_files(
        resolve_path(config["paths"]["synthetic"]) / "e1", dataset.scenario, seed,
    )
    truth = pd.read_csv(truth_path, dtype={"seq_id": "string"}).rename(columns={"seq_id": "user_id"})
    frame = events.merge(
        truth[["user_id", "timestamp", "position", "state_id", "is_change_point", "is_noise"]],
        on=["user_id", "timestamp"], validate="one_to_one",
    )
    if len(frame) != len(events):
        raise ValueError("Missing simulator labels for retained events")
    frame = frame.sort_values(["user_idx", "timestamp"], kind="stable").reset_index(drop=True)
    histories = []
    for _, group in frame.groupby("user_idx", sort=False):
        items = group["item_idx"].to_numpy()
        histories.extend(items[max(0, end - model.max_seq_len):end] for end in range(1, len(items) + 1))
    frame["predicted_state"], frame["distance"] = dynamics(model, histories, device)
    # A missing simulator event breaks continuity, as does a split boundary.
    new_segment = (
        frame["user_idx"].ne(frame["user_idx"].shift())
        | frame["split"].ne(frame["split"].shift())
        | frame["position"].diff().ne(1)
    )
    frame["segment"] = new_segment.cumsum()
    frame["changed"] = frame["is_change_point"] & ~new_segment

    def groups(split):
        return [
            group for _, group in frame.loc[frame["split"].eq(split)].groupby("segment")
            if len(group) > 1
        ]

    def predictions(segments, threshold):
        return [np.r_[False, group["distance"].to_numpy()[1:] >= threshold] for group in segments]

    validation, test = groups("val"), groups("test")
    if not validation or not test:
        raise ValueError("No contiguous validation/test trajectories for switch detection")
    scores = np.concatenate([group["distance"].to_numpy()[1:] for group in validation])
    thresholds = np.quantile(scores, [0.50, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98])
    threshold = max(thresholds, key=lambda cut: detection(validation, predictions(validation, cut), 3)["f1"])
    alerts = predictions(test, threshold)
    count = sum(int(values.sum()) for values in alerts)
    available = sum(len(group) - 1 for group in test)
    shuffled = np.zeros(available, dtype=bool)
    shuffled[rng.choice(available, count, replace=False)] = True
    boundaries = np.cumsum([len(group) - 1 for group in test])[:-1]
    random = [np.r_[False, group] for group in np.split(shuffled, boundaries)]
    eligible = frame.loc[~new_segment & frame["split"].eq("test")]
    masks = {
        "true_change": eligible["is_change_point"],
        "noise_without_change": eligible["is_noise"] & ~eligible["is_change_point"],
        "clean_without_change": ~eligible["is_noise"] & ~eligible["is_change_point"],
    }
    states = frame.loc[frame["split"].eq("test")]
    state_metrics = evaluate_states(states["state_id"], states["predicted_state"])
    return {
        "threshold": float(threshold), "states": state_metrics.as_dict(),
        "switch": detection(test, alerts, 3), "matched_random": detection(test, random, 3),
        "gate_by_event": {
            name: {"n": int(mask.sum()), "mean": float(eligible.loc[mask, "distance"].mean()) if mask.any() else None}
            for name, mask in masks.items()
        },
    }
