"""Analyze causal SASRec representations from the completed E2 and E4 runs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.vq import kmeans2, vq
from scipy.stats import rankdata

from experiments.e1_data import prepare_dataset, scenarios, synthetic_files
from experiments.e1_synthetic import _write_per_user
from experiments.e4_real import prepare as prepare_real
from src.common.config import load_config
from src.common.logging import configure_logging, get_logger
from src.common.paths import resolve_path
from src.data.loaders.common import write_json
from src.evaluation.changepoints import evaluate_changepoints
from src.evaluation.states import evaluate_states, fit_linear_probe
from src.models.nn_common import pad_histories
from src.models.sasrec import SASRec
from src.training.loop import load_checkpoint

CONFIG = "configs/experiments/e5_latent.yaml"
KEYS = ["user_id", "target_timestamp", "target_item_idx"]
LOGGER = get_logger("experiments.e5_latent")


def source(name: str, seed: int, synthetic: dict, real: dict):
    if name in synthetic["experiment"]["presets"]:
        pilot = (name, seed) == ("normal", 42)
        cell = "" if pilot else f"/{name}_s{seed}"
        stage = "e2_history_pilot" if pilot else "e2_history"
        tables = resolve_path(f"results/tables/{stage}{cell}")
        ckpt = resolve_path(f"results/checkpoints/{stage}{cell}/sasrec/model.pt")
        params = dict(synthetic["experiment"]["neural"]["sasrec"])
        params["dropout"] = synthetic["experiment"]["scenario_parameters"][name]["dropout"]
        return ckpt, params, tables / "per_user/sasrec/length_100.csv", tables

    runs = resolve_path(real["paths"]["runs"])
    (record,) = runs.glob(f"{name}__sasrec__{name}__s{seed}__*.json")
    run = json.loads(record.read_text(encoding="utf-8"))
    checkpoint = resolve_path(real["paths"]["checkpoints"]) / run["extra"]["training"]["checkpoint_path"]
    tables = resolve_path(real["paths"]["tables"])
    return checkpoint, run["extra"]["effective_model_params"], tables / run["extra"]["per_user"], run


def encode(model: SASRec, histories: list, batch_size: int) -> np.ndarray:
    device = next(model.parameters()).device
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(histories), batch_size):
            batch = pad_histories(histories[start:start + batch_size], max_length=model.max_seq_len)
            vectors = model.encode_last(batch["sequences"].to(device), batch["lengths"].to(device))
            chunks.append(vectors.cpu().numpy())
    return np.concatenate(chunks)


def trajectories(model: SASRec, events: pd.DataFrame, batch_size: int):
    frame = events.sort_values(["user_idx", "timestamp"], kind="stable").reset_index(drop=True)
    prefixes = []
    for _, group in frame.groupby("user_idx", sort=False):
        items = group["item_idx"].to_numpy(dtype=np.int64, copy=True)
        prefixes.extend(
            items[max(0, end - model.max_seq_len):end] for end in range(1, len(items) + 1)
        )
    vectors = encode(model, prefixes, batch_size)
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)
    distance = np.full(len(frame), np.nan)
    adjacent = frame["user_idx"].eq(frame["user_idx"].shift()).to_numpy()
    distance[1:] = np.where(adjacent[1:], 1 - np.einsum("ij,ij->i", unit[1:], unit[:-1]), np.nan)
    frame["distance"] = distance
    return frame, vectors


def detection(groups: list[pd.DataFrame], predictions: list[np.ndarray], window: int) -> dict:
    measures = [
        evaluate_changepoints(group["changed"].to_numpy(bool), pred, window=window)
        for group, pred in zip(groups, predictions, strict=True)
    ]
    n_true = sum(item.n_true for item in measures)
    n_pred = sum(item.n_predicted for item in measures)
    n_hit = sum(item.n_detected for item in measures)
    n_events = sum(item.n_events for item in measures)
    return {
        "precision": n_hit / n_pred if n_pred else 0.0,
        "recall": n_hit / n_true if n_true else 0.0,
        "f1": 2 * n_hit / (n_pred + n_true) if n_pred + n_true else 0.0,
        "n_events": n_events, "n_true": n_true, "n_predicted": n_pred, "n_detected": n_hit,
        "false_alarms_per_100": 100 * (n_pred - n_hit) / n_events,
        "mean_delay": (
            sum(item.n_detected * (item.mean_delay or 0) for item in measures) / n_hit
            if n_hit else None
        ),
        "mean_absolute_delay": (
            sum(item.n_detected * (item.mean_absolute_delay or 0) for item in measures) / n_hit
            if n_hit else None
        ),
    }


def changepoints(frame: pd.DataFrame, rng, spec: dict) -> list[dict]:
    # Distances and truths span adjacent retained observations only, within a split.
    same = frame["user_idx"].eq(frame["user_idx"].shift()) & frame["split"].eq(frame["split"].shift())
    frame = frame.assign(changed=frame["state_id"].ne(frame["state_id"].shift()) & same)
    val = frame.loc[same & frame["split"].eq("val"), "distance"].to_numpy()
    window = spec["changepoint_tolerance"]

    def groups(split: str):
        return [
            group for _, group in frame[frame["split"] == split].groupby("user_idx")
            if len(group) > 1
        ]

    def threshold_predictions(groups, threshold):
        return [
            np.r_[False, group["distance"].to_numpy()[1:] >= threshold] for group in groups
        ]

    val_groups = groups("val")
    test_groups = groups("test")
    if len(val) == 0 or not test_groups:
        raise ValueError("Changepoint calibration requires validation and test trajectories")
    candidates = np.quantile(val, spec["distance_quantiles"])
    threshold = max(
        candidates,
        key=lambda cut: detection(val_groups, threshold_predictions(val_groups, cut), window)["f1"],
    )
    rate = float(np.mean(val >= threshold))
    methods = {
        "cosine": threshold_predictions(test_groups, threshold),
        "random": [
            np.r_[False, rng.random(len(group) - 1) < rate] for group in test_groups
        ],
        "no_change": [np.zeros(len(group), dtype=bool) for group in test_groups],
    }
    return [
        {"method": method, "threshold": float(threshold) if method == "cosine" else None,
         "validation_alert_rate": rate, **detection(test_groups, predictions, window)}
        for method, predictions in methods.items()
    ]


def synthetic_analysis(dataset, frame, vectors, model, records, spec, seed, rng, output):
    train = frame["split"].eq("train").to_numpy()
    known = frame.loc[train, "state_id"].to_numpy(dtype=np.int64)
    fit = vectors[train]
    classes, counts = np.unique(known, return_counts=True)
    probe = fit_linear_probe(fit, known, alpha=spec["probe_alpha"])
    centroids, _ = kmeans2(
        (fit - probe.mean) / probe.std, len(classes), iter=25, minit="++", seed=seed,
        missing="raise",
    )
    hmm = pd.read_csv(records / "per_user/hmm/length_100.csv")
    targets = pd.DataFrame(
        [(x.user_idx, x.target_timestamp, x.target_item_idx) for x in dataset.test_examples],
        columns=KEYS,
    )
    if not targets.equals(hmm[KEYS]):
        raise ValueError("E5 and E2 HMM test keys differ")
    labels = dataset.history_states["state_id"].to_numpy()
    if not np.array_equal(labels, hmm["true_state"]):
        raise ValueError("E5 and E2 HMM state labels differ")
    endpoint = encode(
        model, [x.history_item_idx for x in dataset.test_examples], spec["batch_size"]
    )
    by_method = {
        "linear_probe": probe.predict(endpoint),
        "kmeans": vq((endpoint - probe.mean) / probe.std, centroids)[0],
        "hmm_e2": hmm["predicted_state"].to_numpy(),
        "random": rng.choice(classes, size=len(labels), p=counts / counts.sum()),
        "majority": np.full(len(labels), classes[counts.argmax()]),
    }
    states = []
    for method, prediction in by_method.items():
        scores = evaluate_states(labels, prediction)
        states.append({
            "method": method, "ari": scores.ari, "nmi": scores.nmi,
            "accuracy": float(np.mean(labels == prediction))
            if method in {"linear_probe", "majority", "random"} else scores.accuracy,
            "accuracy_kind": "direct" if method in {"linear_probe", "majority", "random"}
            else "hungarian_test", "n_test": len(labels), "n_train": len(known),
        })
    test = rng.choice(len(labels), min(len(labels), spec["pca_points"]), replace=False)
    mean = fit.mean(axis=0)
    _, _, directions = np.linalg.svd(fit - mean, full_matrices=False)
    points = (endpoint[test] - mean) @ directions[:2].T
    _write_per_user(output / "pca.csv", pd.DataFrame({
        "pc1": points[:, 0], "pc2": points[:, 1], "state": labels[test],
    }))
    _write_per_user(output / "states.csv", pd.DataFrame(states))
    _write_per_user(output / "changepoints.csv", pd.DataFrame(changepoints(frame, rng, spec)))


def real_analysis(frame: pd.DataFrame, gap_seconds: int, output: Path) -> None:
    adjacent = frame["split"].eq("test") & frame["split"].shift().eq("test")
    adjacent &= frame["user_idx"].eq(frame["user_idx"].shift())
    distance = frame.loc[adjacent, "distance"].to_numpy()
    labels = {
        "action_change": frame["action_type"].ne(frame["action_type"].shift()),
        "session_gap": frame["timestamp"].diff().gt(gap_seconds),
    }
    rows = []
    for proxy, flags in labels.items():
        positive = flags[adjacent].to_numpy(dtype=bool)
        n_pos, n_neg = int(positive.sum()), int((~positive).sum())
        auc = (
            float((rankdata(distance)[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
            if n_pos and n_neg else None
        )
        rows.append({
            "proxy": proxy, "auc": auc, "n_positive": n_pos, "n_negative": n_neg,
            "median_positive": float(np.median(distance[positive])) if n_pos else None,
            "median_negative": float(np.median(distance[~positive])) if n_neg else None,
        })
    _write_per_user(output / "proxies.csv", pd.DataFrame(rows))
    _write_per_user(output / "trajectory_sample.csv", frame.loc[
        adjacent, ["user_idx", "timestamp", "action_type", "distance"]
    ])


def run_cell(name: str, seed: int, config: dict, synthetic: dict, real: dict, tables: Path) -> None:
    spec = config["experiment"]
    output = tables / f"{name}_s{seed}"
    if (output / "done.json").is_file():
        LOGGER.info("Reusing %s", output)
        return
    checkpoint, params, baseline_path, record = source(name, seed, synthetic, real)
    is_synthetic = name in synthetic["experiment"]["presets"]
    if is_synthetic:
        (scenario,) = scenarios(synthetic, [name])
        dataset = prepare_dataset(synthetic, scenario, seed, include_events=True)
    else:
        dataset = prepare_real(record["config"], seed, include_events=True)
    keys = pd.DataFrame(
        [(x.user_idx, x.target_timestamp, x.target_item_idx) for x in dataset.test_examples],
        columns=KEYS,
    )
    if not pd.read_csv(baseline_path)[KEYS].equals(keys):
        raise ValueError("E5 source dataset differs from the trained model cohort")
    events = dataset.events
    rng = np.random.default_rng(seed)
    users = keys["user_id"].unique()
    chosen = rng.choice(users, min(len(users), spec["users_per_cell"]), replace=False)
    events = events.loc[events["user_idx"].isin(chosen)].copy()
    if is_synthetic:
        _, truth_path = synthetic_files(
            resolve_path(synthetic["paths"]["synthetic"]) / "e1", scenario, seed
        )
        truth = pd.read_csv(
            truth_path, usecols=["seq_id", "timestamp", "state_id"], dtype={"seq_id": "string"}
        ).rename(columns={"seq_id": "user_id"})
        events = events.merge(truth, on=["user_id", "timestamp"], how="left", validate="one_to_one")
        if events["state_id"].isna().any():
            raise ValueError("Missing simulator ground truth")
    model = SASRec(n_items=dataset.n_items, **params)
    model._ensure_built(dataset.n_items)
    training = load_checkpoint(checkpoint, model=model)
    device = torch.device("cuda")
    model.to(device).eval()
    LOGGER.info(
        "%s seed %d: analyzing %d users, %d events on %s using %s",
        name, seed, len(chosen), len(events), torch.cuda.get_device_name(), checkpoint,
    )
    frame, vectors = trajectories(model, events, spec["batch_size"])
    if is_synthetic:
        synthetic_analysis(dataset, frame, vectors, model, record, spec, seed, rng, output)
    else:
        real_analysis(frame, config["sessionization"]["gap_seconds"], output)
    write_json(output / "done.json", {
        "dataset": name, "seed": seed, "n_trajectory_users": len(chosen),
        "n_events": len(events), "source_checkpoint": str(checkpoint),
        "source_epoch": training["epoch"], "n_recommendation_targets": len(keys),
    })


def report(tables: Path, cells: list[tuple[str, int]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for artifact in ("states", "changepoints", "proxies"):
        frames = []
        for name, seed in cells:
            path = tables / f"{name}_s{seed}" / f"{artifact}.csv"
            if path.is_file():
                frames.append(pd.read_csv(path).assign(dataset=name, seed=seed))
        _write_per_user(tables / f"{artifact}.csv", pd.concat(frames, ignore_index=True))
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(9, 4))
    points = sorted(tables.glob("*_s42/pca.csv"))
    for axis, path in zip(axes, points, strict=True):
        frame = pd.read_csv(path)
        for state, group in frame.groupby("state"):
            axis.scatter(group["pc1"], group["pc2"], s=7, alpha=0.5, label=str(state))
        axis.set(title=path.parent.name, xlabel="PC1", ylabel="PC2")
        axis.legend(title="Состояние", fontsize=7)
    fig.savefig(tables / "pca.png", dpi=170)
    plt.close(fig)
    (tables / "README.md").write_text(
        "# E5 · Латентные представления\n\n"
        f"Готово {len(cells)} сочетаний набора и seed. Использованы чекпоинты E2 и E4.\n\n"
        "[Состояния](states.csv) · [Смены состояний](changepoints.csv) · "
        "[Косвенные признаки на реальных данных](proxies.csv)\n\n"
        "![Проекция тестовых представлений на компоненты, рассчитанные по train](pca.png)\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="append", default=[])
    parser.add_argument("--worker", nargs=2, metavar=("DATASET", "SEED"))
    args = parser.parse_args()
    config = load_config(CONFIG)
    spec = config["experiment"]
    configure_logging(str(config["logging"]["level"]))
    synthetic, real = (load_config(spec[name]) for name in ("synthetic_config", "real_config"))
    syn, actual = synthetic["experiment"], real["experiment"]
    cells = list(product(syn["presets"], syn["seeds"])) + list(
        product(actual["datasets"], actual["seeds"])
    )
    tables = resolve_path(config["paths"]["tables"])
    if args.worker:
        name, raw_seed = args.worker
        seed = int(raw_seed)
        if (name, seed) not in cells:
            parser.error("Unknown E5 cell")
        run_cell(name, seed, config, synthetic, real, tables)
        return
    if not args.gpu or len(set(args.gpu)) != len(args.gpu):
        parser.error("Supply at least one distinct --gpu")
    for name, seed in cells:
        checkpoint, _, baseline, _ = source(name, seed, synthetic, real)
        for path in (checkpoint, baseline):
            if not path.is_file():
                raise FileNotFoundError(path)

    def lane(gpu: str, jobs: list[tuple[str, int]]) -> list[str]:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        failed = []
        for name, seed in jobs:
            output = tables / f"{name}_s{seed}"
            output.mkdir(parents=True, exist_ok=True)
            with (output / "worker.log").open("a", encoding="utf-8") as log:
                result = subprocess.run(
                    [sys.executable, "-m", "experiments.e5_latent", "--worker", name, str(seed)],
                    env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            if result.returncode or not (output / "done.json").is_file():
                failed.append(output.name)
                LOGGER.error("Failed: %s", output.name)
            else:
                LOGGER.info("Complete: %s", output.name)
        return failed

    LOGGER.info("E5: %d analysis cells using frozen SASRec checkpoints", len(cells))
    with ThreadPoolExecutor(max_workers=len(args.gpu)) as pool:
        jobs = [pool.submit(lane, gpu, cells[i::len(args.gpu)]) for i, gpu in enumerate(args.gpu)]
        failed = [name for job in jobs for name in job.result()]
    if failed:
        raise SystemExit(f"Failed E5 cells: {', '.join(failed)}")
    report(tables, cells)


if __name__ == "__main__":
    main()
