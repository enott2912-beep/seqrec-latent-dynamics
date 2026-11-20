from __future__ import annotations

import numpy as np
import pytest
import torch
from src.models.base import ModelError
from src.models.nn_common import (
    CausalSelfAttention,
    RecommendationLoss,
    TemporalFeatureEncoder,
    TokenEmbedding,
    causal_mask,
    make_next_item_examples,
    pad_histories,
    sample_negatives,
    select_last,
    sequence_lengths,
    shift_sequences,
)


def test_next_item_examples_expand_prefixes() -> None:
    histories, targets = make_next_item_examples(
        [np.array([0, 1, 2]), np.array([3, 4])],
        min_history=1,
    )
    assert [history.tolist() for history in histories] == [[0], [0, 1], [3]]
    assert targets.tolist() == [1, 2, 4]

    clipped, clipped_targets = make_next_item_examples(
        [np.array([0, 1, 2, 3])],
        max_history_len=2,
    )
    assert [history.tolist() for history in clipped] == [[0], [0, 1], [1, 2]]
    assert clipped_targets.tolist() == [1, 2, 3]


def test_next_item_examples_reject_empty_input() -> None:
    with pytest.raises(ModelError):
        make_next_item_examples([np.array([0])])
    with pytest.raises(ModelError):
        make_next_item_examples([np.array([0, 1])], min_history=0)


def test_padding_and_tensor_helpers() -> None:
    batch = pad_histories([[0, 1], [], [2]], max_length=5)
    assert batch["sequences"].tolist() == [[0, 1], [-1, -1], [2, -1]]
    assert batch["lengths"].tolist() == [2, 1, 1]
    assert batch["targets"].tolist() == [0, 0, 0]

    sequences = torch.tensor([[0, 1, -1], [2, -1, -1]])
    assert shift_sequences(sequences).tolist() == [[1, 2, 0], [3, 0, 0]]
    assert sequence_lengths(sequences).tolist() == [2, 1]

    hidden = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)
    selected = select_last(hidden, torch.tensor([2, 3]))
    assert torch.equal(selected, torch.stack([hidden[0, 1], hidden[1, 2]]))


def test_negative_sampling_excludes_targets() -> None:
    torch.manual_seed(0)
    targets = torch.tensor([0, 1, 4])
    negatives = sample_negatives(targets, n_items=5, n_negatives=8)
    assert negatives.shape == (3, 8)
    assert torch.all(negatives != targets.unsqueeze(1))
    with pytest.raises(ModelError):
        sample_negatives(targets, n_items=1, n_negatives=2)


@pytest.mark.parametrize("mode", ["ce", "bpr", "topk"])
def test_recommendation_losses_are_differentiable(mode: str) -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 6, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 5])
    loss = RecommendationLoss(mode, n_items=6, n_negatives=3)(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_recommendation_loss_validation() -> None:
    with pytest.raises(ModelError):
        RecommendationLoss("unknown", n_items=5)
    with pytest.raises(ModelError):
        RecommendationLoss("ce", n_items=5, temperature=0.0)
    loss = RecommendationLoss("ce", n_items=5)
    with pytest.raises(ModelError):
        loss(torch.zeros(2, 4), torch.zeros(2, dtype=torch.long))
    with pytest.raises(ModelError):
        loss(torch.zeros(2, 5), torch.zeros(3, dtype=torch.long))


def test_temporal_and_token_embeddings() -> None:
    encoder = TemporalFeatureEncoder(hidden_dim=6, n_features=2)
    features = torch.randn(2, 3, 2)
    assert encoder(features).shape == (2, 3, 6)

    embedding = TokenEmbedding(5, 6, n_actions=3, temporal_dim=2)
    sequences = torch.tensor([[0, 1, -1]])
    actions = torch.tensor([[1, 2, -1]])
    output = embedding(sequences, actions=actions, temporal=features[:1])
    assert output.shape == (1, 3, 6)
    assert torch.isfinite(output).all()

    with pytest.raises(ModelError):
        embedding(sequences)
    with pytest.raises(ModelError):
        embedding(sequences, actions=actions)


def test_causal_attention_does_not_peek_into_the_future() -> None:
    torch.manual_seed(0)
    attention = CausalSelfAttention(hidden_dim=8, n_heads=2, dropout=0.0)
    values = torch.randn(1, 5, 8)
    changed = values.clone()
    changed[:, 3:] += 10.0
    mask = causal_mask(5, values.device)
    assert mask[0, 1] and not mask[1, 0]

    original = attention(values)
    modified = attention(changed)
    assert torch.allclose(original[:, :3], modified[:, :3])
    assert not torch.allclose(original[:, 3:], modified[:, 3:])
    assert torch.isfinite(attention(values, torch.tensor([5]))).all()
