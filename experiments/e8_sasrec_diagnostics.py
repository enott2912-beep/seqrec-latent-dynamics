"""Reevaluate E5 diagnostics on frozen E8 SASRec checkpoints."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2, vq

from experiments.e1_data import prepare_dataset, scenarios, synthetic_files
from experiments.e4_real import dataset_config, prepare
from experiments.e5_latent import changepoints, encode, real_analysis, trajectories
from src.common.config import load_config
from src.common.paths import resolve_path
from src.data.loaders.common import write_json
from src.evaluation.states import evaluate_states, fit_linear_probe
from src.models.sasrec import SASRec
from src.training.loop import load_checkpoint


def evaluate(record, output):
    result = json.loads(record.read_text())
    name, seed = result["dataset"], result["seed"]
    settings = load_config("configs/experiments/e5_latent.yaml")
    spec = settings["experiment"]
    config = load_config("configs/experiments/e8_control.yaml")
    synthetic = name in ("normal", "hard")
    if synthetic:
        scenario, = scenarios(config, [name])
        dataset = prepare_dataset(config, scenario, seed, include_events=True)
    else:
        dataset = prepare(dataset_config(config, name), seed, include_events=True)
    checkpoint = record.with_name("model.pt")
    model = SASRec(n_items=dataset.n_items, **result["parameters"])
    model._ensure_built(dataset.n_items)
    training = load_checkpoint(checkpoint, model=model, map_location="cpu")
    model.eval()
    rng = np.random.default_rng(seed)
    users = np.unique([example.user_idx for example in dataset.test_examples])
    chosen = rng.choice(users, min(len(users), spec["users_per_cell"]), replace=False)
    events = dataset.events.loc[dataset.events["user_idx"].isin(chosen)]
    if synthetic:
        _, truth_path = synthetic_files(
            resolve_path(config["paths"]["synthetic"]) / "e1", scenario, seed,
        )
        truth = pd.read_csv(truth_path, dtype={"seq_id": "string"}).rename(columns={"seq_id": "user_id"})
        events = events.merge(
            truth[["user_id", "timestamp", "state_id"]], on=["user_id", "timestamp"],
            how="left", validate="one_to_one",
        )
        if events["state_id"].isna().any():
            raise ValueError("Missing simulator ground truth")
    frame, vectors = trajectories(model, events, spec["batch_size"])
    metrics = {"dataset": name, "seed": seed, "source": str(record), "epoch": training["epoch"]}
    if synthetic:
        train = frame["split"].eq("train")
        labels = frame.loc[train, "state_id"].to_numpy()
        probe = fit_linear_probe(vectors[train], labels, alpha=spec["probe_alpha"])
        endpoints = encode(model, [ex.history_item_idx for ex in dataset.test_examples], spec["batch_size"])
        truth = dataset.history_states["state_id"].to_numpy()
        predicted = probe.predict(endpoints)
        metrics["states"] = evaluate_states(truth, predicted).as_dict()
        standardized = (vectors[train] - probe.mean) / probe.std
        classes, counts = np.unique(labels, return_counts=True)
        centroids, _ = kmeans2(standardized, len(classes), iter=25, minit="++", seed=seed, missing="raise")
        clusters = vq((endpoints - probe.mean) / probe.std, centroids)[0]
        metrics["state_controls"] = {
            "kmeans": evaluate_states(truth, clusters).as_dict(),
            "random": evaluate_states(truth, rng.choice(classes, size=len(truth), p=counts/counts.sum())).as_dict(),
            "majority": evaluate_states(truth, np.full(len(truth), classes[counts.argmax()])).as_dict(),
        }
        metrics["probe_accuracy"] = float(np.mean(truth == predicted))
        metrics["changepoints"] = changepoints(frame, rng, spec)
    else:
        output.mkdir(parents=True, exist_ok=True)
        real_analysis(frame, settings["sessionization"]["gap_seconds"], output)
    write_json(output / "done.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", required=True, type=datetime.fromisoformat)
    parser.add_argument("--out", type=Path, default=Path("results/tables/e8_sasrec_diagnostics"))
    args = parser.parse_args()
    roots = Path("results/tables")
    pending = {(name, seed) for name in ("normal", "hard") for seed in range(142, 147)}
    pending.update((name, seed) for name in ("yambda", "retailrocket") for seed in range(42, 47))
    while pending and datetime.now(args.deadline.tzinfo) < args.deadline:
        for name, seed in sorted(pending):
            output = args.out / f"{name}_s{seed}"
            if not (output / "done.json").is_file():
                supplemental = name in ("normal", "hard")
                root = roots / ("e8_supplemental" if supplemental else "e8_control")
                suffix = "_h50" if supplemental else ""
                records = list((root / "confirm" / name / "sasrec").glob(f"s{seed}_*{suffix}/*/result.json"))
                if not records:
                    continue
                record = max(records, key=lambda path: json.loads(path.read_text())["epochs"])
                evaluate(record, output)
                print("DONE", output, flush=True)
            pending.remove((name, seed))
        if pending:
            time.sleep(60)
    if pending:
        print("PENDING", sorted(pending), flush=True)


if __name__ == "__main__":
    main()
