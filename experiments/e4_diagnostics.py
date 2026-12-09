"""Reconstruct fixed E4 test cohorts and summarize scores by observed history."""

from __future__ import annotations

import json
from itertools import product

import pandas as pd

from experiments.e1_synthetic import _write_per_user
from experiments.e4_real import CONFIG, dataset_config, prepare
from src.common.config import load_config
from src.common.paths import resolve_path

KEYS = ["user_id", "target_timestamp", "target_item_idx"]


def main() -> None:
    config = load_config(CONFIG)
    tables = resolve_path(config["paths"]["tables"])
    records = resolve_path(config["paths"]["runs"])
    experiment = config["experiment"]
    runs = {}
    for path in records.glob("*.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        condition = (run["dataset"], run["seed"], run["model"])
        if condition in runs:
            raise ValueError(f"Duplicate E4 condition {condition}")
        runs[condition] = run
    rows = []
    for name, seed in product(experiment["datasets"], experiment["seeds"]):
        spec = dataset_config(config, name)
        examples = prepare(spec, seed).test_examples
        flags = pd.DataFrame(
            [
                {
                    "user_id": x.user_idx,
                    "target_timestamp": x.target_timestamp,
                    "target_item_idx": x.target_item_idx,
                    "target_seen": x.target_item_idx in x.history_item_idx,
                    "session_gap": x.target_timestamp - x.history_end_timestamp
                    > spec["sessionization"]["gap_seconds"],
                }
                for x in examples
            ]
        )
        for model in experiment["models"]:
            run = runs[name, seed, model]
            scores = pd.read_csv(tables / run["extra"]["per_user"])
            if not scores[KEYS].equals(flags[KEYS]) or scores[KEYS].duplicated().any():
                raise ValueError(f"E4 test cohort mismatch: {name} {seed} {model}")
            for field in ("target_seen", "session_gap"):
                values = scores.groupby(flags[field])["ndcg@10"].agg(["mean", "size"])
                for value, row in values.iterrows():
                    rows.append({
                        "dataset": name, "seed": seed, "model": model, "slice": field,
                        "value": bool(value), "ndcg@10": row["mean"], "n_targets": int(row["size"]),
                    })
    _write_per_user(tables / "cohort_slices.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    main()
