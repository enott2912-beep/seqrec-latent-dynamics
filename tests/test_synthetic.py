from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from src.common.config import load_config
from src.common.paths import project_root
from src.synthetic.generator import (
    SyntheticConfig,
    SyntheticError,
    generate_synthetic,
    write_synthetic_dataset,
)

PRESETS = ("easy", "normal", "hard")


def make_config(**overrides: Any) -> dict[str, Any]:
    section: dict[str, Any] = {
        "preset": "test",
        "n_sequences": 40,
        "seq_len_min": 200,
        "seq_len_max": 200,
        "catalog_size": 120,
        "n_states": 3,
        "popularity_alpha": 1.0,
        "distinguishability": 1.0,
        "noise": 0.0,
        "p_stay": 0.8,
        "action_types": ["view", "click", "purchase"],
        "action_separation": 1.0,
        "tau_means": [2.0, 4.0, 8.0],
        "noise_tau_mean": 4.0,
        "initial_state_probs": None,
        "start_timestamp": 1_700_000_000,
        "start_spread_seconds": 1000,
        "output_dir": None,
        "seed": 123,
    }
    section.update(overrides)
    return {"synthetic": section}


def empirical_transitions(ground_truth: pd.DataFrame, n_states: int) -> np.ndarray:
    counts = np.zeros((n_states, n_states), dtype=float)
    for _, group in ground_truth.groupby("seq_id", sort=False):
        states = group["state_id"].to_numpy(dtype=np.int64)
        if states.size > 1:
            np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def item_index(ground_truth: pd.DataFrame) -> np.ndarray:
    return ground_truth["item_id"].str.removeprefix("item").astype(int).to_numpy()


def test_transition_frequencies_match_matrix_a() -> None:
    data = generate_synthetic(
        make_config(n_sequences=200, seq_len_min=300, seq_len_max=300), seed=7
    )
    truth = np.asarray(data.params["process"]["A"], dtype=float)
    empirical = empirical_transitions(data.ground_truth, n_states=truth.shape[0])
    np.testing.assert_allclose(empirical, truth, atol=0.02)


def test_noise_share_matches_epsilon() -> None:
    data = generate_synthetic(
        make_config(n_sequences=100, seq_len_min=200, seq_len_max=200, noise=0.2),
        seed=11,
    )
    observed = float(data.ground_truth["is_noise"].mean())
    assert observed == pytest.approx(0.2, abs=0.02)


def test_oracle_recovery_of_states_from_items() -> None:
    data = generate_synthetic(
        make_config(
            n_sequences=50,
            seq_len_min=200,
            seq_len_max=200,
            catalog_size=300,
            distinguishability=1.0,
            noise=0.0,
        ),
        seed=3,
    )
    item_matrix = np.asarray(data.params["process"]["B"], dtype=float)
    indices = item_index(data.ground_truth)
    predicted = np.argmax(item_matrix[:, indices], axis=0)
    accuracy = float((predicted == data.ground_truth["state_id"].to_numpy()).mean())
    assert accuracy > 0.99


def test_state_durations_are_geometric() -> None:
    stay = 0.9
    data = generate_synthetic(
        make_config(
            n_sequences=80,
            seq_len_min=1000,
            seq_len_max=1000,
            p_stay=stay,
            tau_means=[1.0, 1.0, 1.0],
        ),
        seed=5,
    )
    durations: list[int] = []
    for _, group in data.ground_truth.groupby("seq_id", sort=False):
        states = group["state_id"].to_numpy()
        boundaries = np.flatnonzero(np.diff(states) != 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [states.size]))
        runs = ends - starts
        durations.extend(int(value) for value in runs[:-1])

    expected = 1.0 / (1.0 - stay)
    assert float(np.mean(durations)) == pytest.approx(expected, abs=0.6)


def test_intervals_depend_on_state() -> None:
    tau_means = [2.0, 20.0, 200.0]
    data = generate_synthetic(
        make_config(n_sequences=40, seq_len_min=400, seq_len_max=400, tau_means=tau_means),
        seed=13,
    )
    gt = data.ground_truth.sort_values(["seq_id", "position"]).reset_index(drop=True)
    by_sequence = gt.groupby("seq_id", sort=False)
    deltas = by_sequence["timestamp"].diff()
    # The interval after event t is sampled from the distribution of state t.
    previous_states = by_sequence["state_id"].shift()
    observed = deltas.groupby(previous_states).mean()
    for state, expected in enumerate(tau_means):
        assert float(observed.loc[state]) == pytest.approx(expected, rel=0.15)


def test_change_points_mark_exact_state_switches() -> None:
    data = generate_synthetic(make_config(n_sequences=10), seed=17)
    expected = 0
    for _, group in data.ground_truth.groupby("seq_id", sort=False):
        states = group["state_id"].to_numpy()
        expected += int((np.diff(states) != 0).sum())
    assert int(data.ground_truth["is_change_point"].sum()) == expected
    first = data.ground_truth.groupby("seq_id", sort=False).head(1)
    assert not first["is_change_point"].any()


def test_ground_truth_covers_every_event() -> None:
    data = generate_synthetic(make_config(n_sequences=12), seed=19)
    assert len(data.ground_truth) == len(data.events)
    assert list(data.ground_truth.columns) == [
        "seq_id",
        "position",
        "item_id",
        "action_type",
        "timestamp",
        "state_id",
        "is_change_point",
        "is_noise",
    ]
    assert data.ground_truth["seq_id"].tolist() == data.events["user_id"].tolist()
    assert data.ground_truth["item_id"].tolist() == data.events["item_id"].tolist()
    assert set(data.ground_truth["state_id"]) <= {0, 1, 2}


def test_generation_and_files_are_bitwise_reproducible(tmp_path: Any) -> None:
    config = make_config(n_sequences=6, seq_len_min=60, seq_len_max=60)
    first = generate_synthetic(config, seed=23)
    second = generate_synthetic(config, seed=23)
    pd.testing.assert_frame_equal(first.events, second.events)
    pd.testing.assert_frame_equal(first.ground_truth, second.ground_truth)
    assert first.params == second.params

    left = write_synthetic_dataset(first, tmp_path / "a", seed=23, preset="test")
    right = write_synthetic_dataset(second, tmp_path / "b", seed=23, preset="test")
    assert left.events_path.read_bytes() == right.events_path.read_bytes()
    assert left.ground_truth_path.read_bytes() == right.ground_truth_path.read_bytes()
    assert left.params_path.read_bytes() == right.params_path.read_bytes()


def test_different_seeds_differ_but_keep_shape() -> None:
    config = make_config(n_sequences=5, seq_len_min=50, seq_len_max=50)
    first = generate_synthetic(config, seed=1)
    second = generate_synthetic(config, seed=2)
    assert len(first.events) == len(second.events)
    assert not first.events["item_id"].equals(second.events["item_id"])


def test_presets_meet_specification() -> None:
    directory = project_root() / "configs" / "synthetic"
    for preset in PRESETS:
        config = load_config(directory / f"{preset}.yaml")
        spec = SyntheticConfig.from_mapping(config)
        assert spec.preset == preset
        assert 3 <= spec.n_states <= 8
        assert spec.catalog_size >= 1000
        assert spec.n_sequences >= 10_000
        assert 50 <= spec.seq_len_min <= spec.seq_len_max <= 200
        assert len(spec.tau_means) == spec.n_states
        assert len(spec.stay_probs) == spec.n_states


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_states": 2},
        {"n_states": 9},
        {"catalog_size": 2, "n_states": 3},
        {"distinguishability": 1.5},
        {"noise": -0.1},
        {"seq_len_min": 0},
        {"p_stay": 1.0},
        {"tau_means": [1.0, 2.0]},
    ],
)
def test_invalid_configs_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(SyntheticError):
        SyntheticConfig.from_mapping(make_config(**overrides))
