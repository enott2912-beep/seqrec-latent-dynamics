from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from src.evaluation.states import evaluate_states
from src.models.base import ModelError, to_sequence_batch
from src.models.hmm import DiscreteHMM
from src.models.knn import ItemKNN, SessionKNN
from src.models.markov import MarkovChain
from src.models.popularity import DecayPopularity, MostPopularity


def count_scores(model, history: list[int]) -> np.ndarray:
    scores = model.predict_scores(history)
    assert scores.shape == (model.n_items,)
    assert np.isfinite(scores).all()
    return scores


def test_sequence_batch_from_sequences_and_frame() -> None:
    batch = to_sequence_batch([[0, 1, -1, 2], [2, 3]], n_items=4)
    assert batch.n_items == 4
    assert [sequence.tolist() for sequence in batch.sequences] == [[0, 1, 2], [2, 3]]
    assert not batch.has_timestamps

    frame = pd.DataFrame(
        {
            "user_idx": [1, 1, 0, 0],
            "item_idx": [2, 0, 1, 0],
            "timestamp": [20, 30, 5, 10],
        }
    )
    batch = to_sequence_batch(frame)
    assert batch.has_timestamps
    assert [sequence.tolist() for sequence in batch.sequences] == [[1, 0], [2, 0]]
    assert [times.tolist() for times in batch.timestamps] == [[5, 10], [20, 30]]


def test_most_popularity_ranks_frequency() -> None:
    model = MostPopularity().fit([[0, 1, 1, 2], [1, 1]])
    scores = count_scores(model, [0])
    assert int(np.argmax(scores)) == 1
    assert scores[1] > scores[0] > 0


def test_decay_popularity_prefers_recent_events() -> None:
    frame = pd.DataFrame(
        {
            "user_idx": [0, 0, 0],
            "item_idx": [0, 0, 1],
            "timestamp": [0, 1, 100_000],
        }
    )
    fast = DecayPopularity(half_life_seconds=100.0).fit(frame)
    assert int(np.argmax(fast.predict_scores([]))) == 1
    slow = DecayPopularity(half_life_seconds=1_000_000.0).fit(frame)
    assert int(np.argmax(slow.predict_scores([]))) == 0


def test_item_knn_scores_cooccurring_items() -> None:
    model = ItemKNN(k_neighbors=10).fit([[0, 1], [0, 1], [2, 3], [2, 3]])
    scores = count_scores(model, [0])
    assert scores[1] > 0.0
    assert scores[2] == 0.0
    assert scores[0] == 0.0
    assert int(np.argmax(scores)) == 1


def test_session_knn_uses_multiple_history_items() -> None:
    model = SessionKNN(k_neighbors=10, session_window=5, position_decay=1.0).fit(
        [[0, 2, 1], [0, 2, 1], [1, 3], [1, 3]]
    )
    scores = count_scores(model, [0, 1])
    assert scores[2] > 0.0
    assert scores[3] > 0.0


def test_knn_respects_neighbour_cap() -> None:
    model = ItemKNN(k_neighbors=1).fit([[0, 1, 2, 3, 4]])
    assert all(indices.size <= 1 for indices in model.neighbor_indices_)


def test_markov_learns_deterministic_transitions() -> None:
    model = MarkovChain(alpha=0.0).fit([[0, 1], [0, 1], [1, 2]])
    assert int(np.argmax(count_scores(model, [0]))) == 1
    assert int(np.argmax(count_scores(model, [1]))) == 2


def test_markov_smoothing_and_fallback() -> None:
    model = MarkovChain(alpha=1.0).fit([[0, 1, 2]])
    scores = count_scores(model, [0])
    assert scores[2] > 0.0
    assert scores[1] > scores[2]
    fallback = count_scores(model, [])
    assert int(np.argmax(fallback)) == 0

    MarkovChain(alpha=0.0, fallback="uniform").fit([[0, 1]])
    with pytest.raises(ModelError):
        MarkovChain(fallback="invalid")


def test_hmm_learns_and_separates_states() -> None:
    rng = np.random.default_rng(0)
    sequences = []
    true_states = []
    for _ in range(12):
        for state, items in ((0, (0, 1)), (1, (2, 3))):
            sequence = rng.choice(items, size=30)
            sequences.append(sequence)
            true_states.append(np.full(sequence.size, state))

    model = DiscreteHMM(n_states=2, n_iter=25, n_restarts=2, seed=1).fit(sequences)
    assert model.log_likelihood_ is not None
    assert np.isfinite(model.log_likelihood_)
    assert model.n_states == 2

    scores_a = count_scores(model, [0, 1, 0])
    scores_b = count_scores(model, [2, 3, 2])
    assert int(np.argmax(scores_a)) in {0, 1}
    assert int(np.argmax(scores_b)) in {2, 3}
    assert model.predict_state([0, 1, 0]) != model.predict_state([2, 3, 2])

    posteriors = model.predict_state_posteriors([0, 1, 0])
    np.testing.assert_allclose(posteriors.sum(axis=1), 1.0)
    path = model.predict_state_path([0, 1, 0, 1])
    assert path.shape == (4,)
    assert set(path.tolist()) <= {0, 1}

    predicted = np.concatenate(
        [model.predict_state_path(sequence, method="viterbi") for sequence in sequences]
    )
    truth = np.concatenate(true_states)
    metrics = evaluate_states(truth, predicted)
    assert metrics.accuracy > 0.9


def test_models_can_be_fit_from_frame_and_return_params() -> None:
    frame = pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 1],
            "item_idx": [0, 1, 1, 2],
            "timestamp": [1, 2, 3, 4],
        }
    )
    for model in (MostPopularity(), DecayPopularity(), ItemKNN(), MarkovChain()):
        model.fit(frame)
        assert model.get_params()["name"] == model.name
        assert count_scores(model, [1]).shape == (3,)


def test_model_validation_errors() -> None:
    with pytest.raises(ModelError):
        to_sequence_batch([])
    with pytest.raises(ModelError):
        to_sequence_batch([[0, 5]], n_items=3)
    with pytest.raises(ModelError):
        MostPopularity(smoothing=-1)
    with pytest.raises(ModelError):
        MarkovChain(alpha=-1)
    with pytest.raises(ModelError):
        ItemKNN(k_neighbors=0)
    with pytest.raises(ModelError):
        SessionKNN(position_decay=0.0)
    with pytest.raises(ModelError):
        DiscreteHMM(n_states=3).fit([[0, 1]])
    with pytest.raises(ModelError):
        DiscreteHMM(n_states=2).predict_scores([0])
