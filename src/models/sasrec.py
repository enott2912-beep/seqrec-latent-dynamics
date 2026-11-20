"""SASRec with causal self-attention and learned positional embeddings."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.base import ModelError
from src.models.nn_common import (
    TokenEmbedding,
    TorchSequenceRecommender,
    TransformerBlock,
    select_last,
    sequence_lengths,
)
from src.training.loop import TrainingConfig


class SASRec(TorchSequenceRecommender):
    name = "sasrec"

    def __init__(
        self,
        n_items: int | None = None,
        *,
        hidden_dim: int = 64,
        n_layers: int = 2,
        n_heads: int = 2,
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
        if hidden_dim < 1:
            raise ModelError("hidden_dim must be positive")
        if n_layers < 1:
            raise ModelError("n_layers must be positive")
        if n_heads < 1 or hidden_dim % n_heads != 0:
            raise ModelError("hidden_dim must be divisible by a positive n_heads")
        if not 0.0 <= dropout < 1.0:
            raise ModelError("dropout must be in [0, 1)")
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dropout = dropout

    def _build_layers(self) -> None:
        if self.n_items is None:
            raise ModelError("n_items must be set before building SASRec")
        self.embedding = TokenEmbedding(
            self.n_items,
            self.hidden_dim,
            n_actions=self.n_actions,
            temporal_dim=self.temporal_dim,
            dropout=self.dropout,
        )
        self.position_embedding = nn.Embedding(self.max_seq_len, self.hidden_dim)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(self.hidden_dim, self.n_heads, self.dropout)
                for _ in range(self.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.output = nn.Linear(self.hidden_dim, self.n_items)

    def _hidden_sequence(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        temporal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_built:
            raise ModelError("SASRec must be fit or built before forward")
        if sequences.dim() != 2:
            raise ModelError("sequences must have shape [B, L]")
        length = sequences.size(1)
        if length > self.max_seq_len:
            raise ModelError(f"sequence length {length} exceeds max_seq_len={self.max_seq_len}")
        if lengths is None:
            lengths = sequence_lengths(sequences)
        safe_lengths = lengths.clamp(min=1, max=length).to(sequences.device)

        hidden = self.embedding(sequences, actions=actions, temporal=temporal)
        positions = torch.arange(length, device=sequences.device).unsqueeze(0)
        hidden = hidden + self.position_embedding(positions)
        for block in self.blocks:
            hidden = block(hidden, safe_lengths)
        return self.norm(hidden), safe_lengths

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
            "hidden_dim": self.hidden_dim,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "dropout": self.dropout,
        }


def build_sasrec(params: dict[str, Any] | None = None, **overrides: Any) -> SASRec:
    merged = dict(params or {})
    merged.update(overrides)
    return SASRec(**merged)


__all__ = ["SASRec", "build_sasrec"]
