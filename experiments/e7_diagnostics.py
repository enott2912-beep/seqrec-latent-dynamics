"""Evaluate PredictionSwitch on recorded test targets and synthetic regimes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.e1_data import Scenario, prepare_dataset, synthetic_files
from experiments.e1_synthetic import _build_neural
from experiments.e4_real import prepare as prepare_real
from experiments.e5_latent import KEYS, changepoints
from experiments.e6_transfer import read_run
from src.common.paths import resolve_path
from src.data.loaders.common import write_json
from src.evaluation.states import evaluate_states
from src.models.nn_common import pad_histories
from src.training.loop import load_checkpoint

CHANGEPOINT_CONFIG = {
    "changepoint_tolerance": 3,
    "distance_quantiles": [0.50, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98],
}


@torch.inference_mode()
def dynamics(model, histories, device, batch_size=128):
    states, switches = [], []
    for start in range(0, len(histories), batch_size):
        batch = pad_histories(histories[start : start + batch_size], max_length=model.max_seq_len)
        _, _, state, change = model._trace(batch["sequences"].to(device))
        states.extend(state.argmax(dim=-1).cpu().tolist())
        last = (batch["lengths"].to(device) - 1)[:, None]
        switches.extend(change.gather(1, last).squeeze(1).cpu().tolist())
    return states, switches


def diagnose(path: Path, device: str) -> None:
    run = read_run(path)
    config, seed = run["config"], run["seed"]
    suffix = path.resolve().parent.relative_to(resolve_path(config["paths"]["runs"]))
    tables = resolve_path(config["paths"]["tables"]) / suffix
    destination = tables / "e7_diagnostics" / f"{path.stem}.json"
    if destination.exists():
        return
    synthetic = run["dataset"] == "synthetic"
    if synthetic:
        scenario = Scenario(run["preset"], config["experiment"]["run"]["synthetic"])
        dataset = prepare_dataset(config, scenario, seed, include_events=True)
    else:
        dataset = prepare_real(config, seed)

    per_user = pd.read_csv(tables / run["extra"]["per_user"])
    examples = dataset.test_examples
    keys = pd.DataFrame(
        [(x.user_idx, x.target_timestamp, x.target_item_idx) for x in examples], columns=KEYS
    )
    if not keys.equals(per_user[KEYS]):
        raise ValueError(f"{path}: test targets differ from the original run")
    limit = config["experiment"]["neural"].get(run["model"], {}).get("max_seq_len", 50)
    seen = np.asarray([x.target_item_idx in x.history_item_idx[-limit:] for x in examples])
    result = {
        "dataset": run["preset"] if synthetic else run["dataset"],
        "model": run["model"],
        "seed": seed,
        "slices": [
            {
                "seen_in_window": flag,
                "n_test": int((seen == flag).sum()),
                "ndcg@10": float(per_user.loc[seen == flag, "ndcg@10"].mean())
                if (seen == flag).any() else None,
            }
            for flag in (True, False)
        ],
    }
    if synthetic and run["model"].startswith("prediction_switch"):
        model = _build_neural(
            run["model"], dataset.n_items, run["extra"]["effective_model_params"], {}
        )
        model._ensure_built(dataset.n_items)
        checkpoint = resolve_path(config["paths"]["checkpoints"]) / suffix / (
            run["extra"]["training"]["checkpoint_path"]
        )
        load_checkpoint(checkpoint, model=model)
        model.to(device).eval()
        states, _ = dynamics(model, [x.history_item_idx for x in examples], device)
        metrics = evaluate_states(dataset.history_states["state_id"].tolist(), states)
        result["states"] = {"ari": float(metrics.ari), "nmi": float(metrics.nmi)}

        rng = np.random.default_rng(seed)
        users = keys["user_id"].unique()
        selected = rng.choice(users, min(256, len(users)), replace=False)
        events = dataset.events.loc[dataset.events["user_idx"].isin(selected)]
        _, truth_path = synthetic_files(
            resolve_path(config["paths"]["synthetic"]) / "e1", scenario, seed
        )
        truth = pd.read_csv(
            truth_path,
            usecols=["seq_id", "timestamp", "state_id"],
            dtype={"seq_id": "string"},
        ).rename(columns={"seq_id": "user_id"})
        frame = events.merge(truth, on=["user_id", "timestamp"], validate="one_to_one")
        if len(frame) != len(events):
            raise ValueError(f"{path}: missing simulator state labels")
        frame = frame.sort_values(["user_idx", "timestamp"], kind="stable").reset_index(drop=True)
        histories = []
        for _, group in frame.groupby("user_idx", sort=False):
            items = group["item_idx"].to_numpy()
            histories.extend(items[max(0, end - limit):end] for end in range(1, len(items) + 1))
        _, frame["distance"] = dynamics(model, histories, device)
        rows = changepoints(frame, rng, CHANGEPOINT_CONFIG)
        for row in rows:
            if row["method"] == "cosine":
                row["method"] = "prediction_switch"
        result["changepoints"] = rows

    write_json(destination, result)
    print(destination, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--full-only", action="store_true")
    args = parser.parse_args()
    for root in args.runs:
        for path in sorted(root.rglob("*.json")) if root.is_dir() else [root]:
            if args.full_only:
                run = read_run(path)
                if run["dataset"] == "synthetic" and (
                    run["config"]["experiment"]["run"]["synthetic"]["n_sequences"] != 10000
                ):
                    continue
            diagnose(path, args.device)


if __name__ == "__main__":
    main()
