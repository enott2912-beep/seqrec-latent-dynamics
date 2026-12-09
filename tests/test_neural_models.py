from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from src.models.base import ModelError
from src.models.gru4rec import GRU4Rec, build_gru4rec
from src.models.mamba4rec import Mamba4Rec, _selective_scan
from src.models.sasrec import SASRec, build_sasrec
from src.training.loop import TrainingConfig


def _sequences() -> list[np.ndarray]:
    return [
        np.array([0, 1, 0, 1, 0, 1, 0, 1]),
        np.array([2, 3, 2, 3, 2, 3, 2, 3]),
        np.array([0, 2, 1, 3, 0, 2, 1, 3]),
        np.array([1, 3, 1, 3, 1, 3, 1, 3]),
    ]


def _config(tmp_path: Path, name: str) -> TrainingConfig:
    return TrainingConfig(
        epochs=2,
        batch_size=8,
        lr=0.01,
        grad_clip=1.0,
        patience=2,
        seed=42,
        device="cpu",
        checkpoint_dir=tmp_path,
        checkpoint_name=name,
        log_path=tmp_path / f"{name}.csv",
        validation_fraction=0.0,
    )


def _gru(tmp_path: Path, *, seed: int = 42, epochs: int = 2) -> GRU4Rec:
    config = _config(tmp_path, "gru.pt")
    config = TrainingConfig(**{**config.as_dict(), "seed": seed, "epochs": epochs})
    return GRU4Rec(
        embedding_dim=8,
        hidden_dim=8,
        n_layers=1,
        dropout=0.0,
        loss="ce",
        max_seq_len=20,
        training_config=config,
    )


def _sasrec(tmp_path: Path) -> SASRec:
    return SASRec(
        hidden_dim=8,
        n_layers=1,
        n_heads=2,
        dropout=0.0,
        loss="ce",
        max_seq_len=20,
        training_config=_config(tmp_path, "sasrec.pt"),
    )


def _mamba(tmp_path: Path) -> Mamba4Rec:
    return Mamba4Rec(
        hidden_dim=8, d_state=4, max_seq_len=20,
        training_config=_config(tmp_path, "mamba4rec.pt"),
    )


@pytest.mark.parametrize("factory", [_gru, _sasrec, _mamba])
def test_neural_models_fit_predict_and_encode(tmp_path: Path, factory) -> None:
    model = factory(tmp_path).fit(_sequences(), n_items=4)
    assert model.is_built
    assert model.n_items == 4
    assert model.training_history_ is not None
    assert len(model.training_history_.records) == 2
    assert model.checkpoint_path is not None and model.checkpoint_path.exists()

    scores = model.predict_scores([0, 1, 0])
    assert scores.shape == (4,)
    assert np.isfinite(scores).all()
    batch = model.predict_scores_batch([[0, 1], [], [2, 3]])
    assert batch.shape == (3, 4)
    assert model.encode([0, 1, 0]).shape == (8,)

    parameters = model.get_params()
    assert parameters["name"] == model.name
    assert parameters["n_items"] == 4
    assert model.n_parameters > 0


@pytest.mark.parametrize("length", [1, 2, 5, 50])
def test_selective_scan_matches_recurrence(length: int) -> None:
    decay = torch.rand(2, length, 3, 4, requires_grad=True)
    drive = torch.randn(2, length, 3, 4, requires_grad=True)
    state = torch.zeros_like(drive[:, 0])
    states = []
    for step in range(length):
        state = decay[:, step] * state + drive[:, step]
        states.append(state)
    expected = torch.stack(states, dim=1)
    actual = _selective_scan(decay, drive)
    torch.testing.assert_close(actual, expected)
    gradients = [
        torch.autograd.grad(output.square().sum(), (decay, drive), materialize_grads=True)
        for output in (expected, actual)
    ]
    for wanted, measured in zip(*gradients, strict=True):
        torch.testing.assert_close(measured, wanted)


def test_gru_all_positions_and_alias(tmp_path: Path) -> None:
    model = _gru(tmp_path, epochs=1).fit(_sequences(), n_items=4)
    sequences = torch.tensor([[0, 1, 0], [2, 3, -1]])
    lengths = torch.tensor([3, 2])
    logits = model.forward_all(sequences, lengths)
    assert logits.shape == (2, 3, 4)
    assert torch.isfinite(logits).all()
    built = build_gru4rec({"n_items": 5, "embedding_dim": 4, "hidden_dim": 4})
    assert built.n_items == 5


def test_sasrec_is_causal(tmp_path: Path) -> None:
    model = _sasrec(tmp_path).fit(_sequences(), n_items=4)
    sequences = torch.tensor([[0, 1, 2, 3, 0]])
    changed = sequences.clone()
    changed[:, 2:] = torch.tensor([3, 0, 1])
    original = model.forward_all(sequences)
    modified = model.forward_all(changed)
    assert torch.allclose(original[:, :2], modified[:, :2])
    assert not torch.allclose(original[:, 2:], modified[:, 2:])
    assert torch.isfinite(original).all()


def test_neural_models_are_deterministic(tmp_path: Path) -> None:
    first = _gru(tmp_path, seed=42, epochs=2).fit(_sequences(), n_items=4)
    second = _gru(tmp_path, seed=42, epochs=2).fit(_sequences(), n_items=4)
    assert np.allclose(first.predict_scores([0, 1, 0]), second.predict_scores([0, 1, 0]))


def test_neural_model_validation(tmp_path: Path) -> None:
    with pytest.raises(ModelError):
        GRU4Rec(embedding_dim=0)
    with pytest.raises(ModelError):
        SASRec(hidden_dim=8, n_heads=3)
    with pytest.raises(ModelError):
        _gru(tmp_path).predict_scores([0, 1])
    with pytest.raises(ModelError):
        _gru(tmp_path).encode([0, 1])
    with pytest.raises(ModelError):
        _gru(tmp_path).predict_state([0, 1])

    model = _gru(tmp_path, epochs=1).fit(_sequences(), n_items=4)
    with pytest.raises(ModelError):
        model.predict_scores([4])
    with pytest.raises(ModelError):
        build_sasrec({"n_items": 4, "hidden_dim": 8, "n_heads": 3})
