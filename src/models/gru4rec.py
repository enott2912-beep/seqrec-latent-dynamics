"""GRU4Rec with configurable CE, BPR or sampled-softmax training losses."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.base import ModelError
from src.models.nn_common import (
    TokenEmbedding,
    TorchSequenceRecommender,
    select_last,
    sequence_lengths,
)
from src.training.loop import TrainingConfig


class GRU4Rec(TorchSequenceRecommender):
    name = "gru4rec"

    def __init__(
        self,
        n_items: int | None = None,
        *,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 1,
        dropout: float = 0.1,
        loss: str = "ce",
        n_negatives: int = 100,
        temperature: float = 1.0,
        max_seq_len: int = 200,
        n_actions: int = 0,
        temporal_dim: int = 0,
        training_config: TrainingConfig | None = None,
    ) -> None:
        super().__init__(
            n_items,
            loss=loss,
            n_negatives=n_negatives,
            temperature=temperature,
            max_seq_len=max_seq_len,
            n_actions=n_actions,
            temporal_dim=temporal_dim,
            training_config=training_config,
        )
        if embedding_dim < 1 or hidden_dim < 1:
            raise ModelError("embedding_dim and hidden_dim must be positive")
        if n_layers < 1:
            raise ModelError("n_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ModelError("dropout must be in [0, 1)")
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout = dropout

    def _build_layers(self) -> None:
        if self.n_items is None:
            raise ModelError("n_items must be set before building GRU4Rec")
        self.embedding = TokenEmbedding(
            self.n_items,
            self.embedding_dim,
            n_actions=self.n_actions,
            temporal_dim=self.temporal_dim,
            dropout=self.dropout,
        )
        self.gru = nn.GRU(
            self.embedding_dim,
            self.hidden_dim,
            num_layers=self.n_layers,
            batch_first=True,
            dropout=self.dropout if self.n_layers > 1 else 0.0,
        )
        self.output = nn.Linear(self.hidden_dim, self.n_items)

    def _hidden_sequence(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        temporal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_built:
            raise ModelError("GRU4Rec must be fit or built before forward")
        if lengths is None:
            lengths = sequence_lengths(sequences)
        safe_lengths = lengths.clamp(min=1, max=sequences.size(1)).to("cpu")
        embedded = self.embedding(sequences, actions=actions, temporal=temporal)
        packed = pack_padded_sequence(
            embedded,
            safe_lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_hidden, _ = self.gru(packed)
        hidden, _ = pad_packed_sequence(
            packed_hidden,
            batch_first=True,
            total_length=sequences.size(1),
        )
        return hidden, lengths.clamp(min=1, max=sequences.size(1)).to(hidden.device)

    def forward(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        temporal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden, safe_lengths = self._hidden_sequence(sequences, lengths, actions, temporal)
        return self.output(select_last(hidden, safe_lengths))

    def forward_all(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        temporal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden, _ = self._hidden_sequence(sequences, lengths, actions, temporal)
        return self.output(hidden)

    def encode_last(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        hidden, safe_lengths = self._hidden_sequence(sequences, lengths)
        return select_last(hidden, safe_lengths)

    def _architecture_params(self) -> dict[str, Any]:
        return {
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "n_layers": self.n_layers,
            "dropout": self.dropout,
        }


def build_gru4rec(params: dict[str, Any] | None = None, **overrides: Any) -> GRU4Rec:
    merged = dict(params or {})
    merged.update(overrides)
    return GRU4Rec(**merged)


__all__ = ["GRU4Rec", "build_gru4rec"]
