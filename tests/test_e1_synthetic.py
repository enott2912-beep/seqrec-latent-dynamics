from pathlib import Path

import numpy as np
import pandas as pd
from experiments import e1_data
from experiments.e1_synthetic import evaluate_examples
from src.common.config import load_config
from src.data.dataset import NextItemExample


def test_e1_cohort_uses_training_frequencies(tmp_path: Path, monkeypatch) -> None:
    rows = [
        ("warm", "a", 1),
        ("warm", "a", 2),
        ("warm", "rare", 3),
        ("warm", "rare", 4),
        ("warm", "a", 5),
        ("cold", "a", 6),
        ("warm", "a", 7),
        ("warm", "rare", 8),
        ("cold", "a", 9),
    ]
    raw = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp"])
    raw["action_type"] = "view"
    events, truth = tmp_path / "events.csv", tmp_path / "truth.csv"
    raw.to_csv(events, index=False)
    raw.rename(columns={"user_id": "seq_id"}).assign(state_id=0).to_csv(truth, index=False)
    monkeypatch.setattr(e1_data, "synthetic_files", lambda *_: (events, truth))
    monkeypatch.setattr(e1_data, "split_boundaries_from_quantiles", lambda *a, **kw: (3, 6))
    config = load_config("configs/experiments/e1_cpu.yaml", ["data.min_user_events=1"])
    scenario = e1_data.Scenario("fixture", {})

    prepared = e1_data.prepare_dataset(config, scenario, seed=42, data_dir=tmp_path)

    assert prepared.n_items == 1
    assert prepared.train["timestamp"].tolist() == [1, 2]
    assert prepared.metadata["n_train_users"] == 1
    assert [example.target_timestamp for example in prepared.val_examples] == [5]
    assert [example.target_timestamp for example in prepared.test_examples] == [7]
    assert prepared.test_examples[0].history_end_timestamp == 5


def test_cpu_validation_sensitivity_uses_a_different_cutoff() -> None:
    reference = load_config("configs/experiments/e1_cpu.yaml")["experiment"]
    alternate = load_config("configs/experiments/e1_cpu_val75.yaml")["experiment"]
    assert reference["split"]["train_quantile"] == alternate["split"]["train_quantile"]
    assert alternate["split"]["val_quantile"] == 0.75
    assert reference["split"]["val_quantile"] == 0.8


def test_e1_ranking_breaks_ties_consistently_and_masks_repeat_targets() -> None:
    class PredictTies:
        def predict_scores(self, history):
            return np.ones(3)

    example = NextItemExample(0, 1, 3, 1, "test", (1,), 2)
    settings = {"neural": False, "ks": (1, 10), "batch_size": 4, "diagnostics": True}
    metrics, per_user = evaluate_examples(
        PredictTies(), [example], 3, repeat_policy="allow", **settings
    )
    assert per_user["rank"].tolist() == [2]
    assert metrics["recall@1"] == 0
    assert metrics["mrr"] == 0.5

    metrics, _ = evaluate_examples(PredictTies(), [example], 3, repeat_policy="exclude", **settings)
    assert metrics["recall@10"] == 0
    assert metrics["mrr"] == 0
    assert metrics["coverage@10"] == 2 / 3
