"""Mamba4Rec with a selective Mamba-1 scan implemented in PyTorch."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import ModelError
from src.models.nn_common import (
    TorchSequenceRecommender,
    select_last,
    sequence_lengths,
    shift_sequences,
)


def _selective_scan(decay: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
    """Scan h[t] = decay[t] * h[t-1] + drive[t] with zero initial state."""
    length = drive.size(1)
    if length == 1:
        return drive

    # Compose adjacent affine updates, then recover the intervening states.
    pairs = length // 2
    even = drive[:, ::2]
    odd_decay = decay[:, 1::2]
    odd = _selective_scan(
        odd_decay * decay[:, :2 * pairs:2],
        odd_decay * even[:, :pairs] + drive[:, 1::2],
    )
    preceding = F.pad(odd, (0, 0, 0, 0, 1, 0))[:, :even.size(1)]
    even = even + decay[:, ::2] * preceding
    full_pairs = torch.stack((even[:, :pairs], odd), dim=2).flatten(1, 2)
    return torch.cat((full_pairs, even[:, pairs:]), dim=1)


class MambaBlock(nn.Module):
    def __init__(self, hidden_dim: int, d_state: int, d_conv: int, expand: int) -> None:
        super().__init__()
        inner = hidden_dim * expand
        self.d_state = d_state
        self.dt_rank = math.ceil(hidden_dim / 16)
        self.in_proj = nn.Linear(hidden_dim, 2 * inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, d_conv, groups=inner, padding=d_conv - 1)
        self.select = nn.Linear(inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, inner)
        self.log_decay = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(inner, 1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, hidden_dim, bias=False)
        for projection in (self.in_proj, self.select, self.out_proj):
            nn.init.normal_(projection.weight, std=0.02)
        bound = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -bound, bound)
        dt = torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)).exp()
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        length = values.size(1)
        x, gate = self.in_proj(values).chunk(2, dim=-1)
        x = F.silu(self.conv(x.transpose(1, 2))[..., :length].transpose(1, 2))
        dt, write, read = self.select(x).split((self.dt_rank, self.d_state, self.d_state), dim=-1)
        step = F.softplus(self.dt_proj(dt))
        decay = torch.exp(-step.unsqueeze(-1) * self.log_decay.exp())
        drive = (step * x).unsqueeze(-1) * write.unsqueeze(-2)
        state = _selective_scan(decay, drive)
        y = (state * read.unsqueeze(-2)).sum(-1) + self.skip * x
        return self.out_proj(y * F.silu(gate))


class MambaRecLayer(nn.Module):
    def __init__(self, hidden_dim: int, d_state: int, d_conv: int, expand: int,
                 dropout: float, stacked: bool) -> None:
        super().__init__()
        self.mamba = MambaBlock(hidden_dim, d_state, d_conv, expand)
        self.stacked = stacked
        self.dropout = nn.Dropout(dropout)
        self.mamba_norm = nn.LayerNorm(hidden_dim, eps=1e-12)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim, eps=1e-12)
        for linear in (self.ffn[0], self.ffn[3]):
            nn.init.normal_(linear.weight, std=0.02)
            nn.init.zeros_(linear.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(self.mamba(values))
        if self.stacked:
            hidden = hidden + values
        hidden = self.mamba_norm(hidden)
        return self.ffn_norm(hidden + self.ffn(hidden))


class Mamba4Rec(TorchSequenceRecommender):
    name = "mamba4rec"

    def __init__(
        self, n_items: int | None = None, *, hidden_dim: int = 64, n_layers: int = 1,
        d_state: int = 32, d_conv: int = 4, expand: int = 2, dropout: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(n_items, **kwargs)
        if min(hidden_dim, n_layers, d_state, d_conv, expand) < 1:
            raise ModelError("Mamba4Rec architecture dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ModelError("dropout must be in [0, 1)")
        if self.n_actions or self.temporal_dim:
            raise ModelError("Mamba4Rec accepts item histories only")
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.dropout = dropout

    def _build_layers(self) -> None:
        self.embedding = nn.Embedding(self.n_items + 1, self.hidden_dim, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.input_dropout = nn.Dropout(self.dropout)
        self.input_norm = nn.LayerNorm(self.hidden_dim, eps=1e-12)
        self.layers = nn.Sequential(*(
            MambaRecLayer(
                self.hidden_dim, self.d_state, self.d_conv, self.expand,
                self.dropout, self.n_layers > 1,
            )
            for _ in range(self.n_layers)
        ))

    def _hidden(self, sequences: torch.Tensor) -> torch.Tensor:
        if not self.is_built:
            raise ModelError("Mamba4Rec must be fit or built before forward")
        embedded = self.embedding(shift_sequences(sequences))
        return self.layers(self.input_norm(self.input_dropout(embedded)))

    def encode_last(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return select_last(self._hidden(sequences), lengths.clamp(min=1, max=sequences.size(1)))

    def forward(self, sequences: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is None:
            lengths = sequence_lengths(sequences)
        return F.linear(self.encode_last(sequences, lengths), self.embedding.weight[1:])

    def forward_all(self, sequences: torch.Tensor) -> torch.Tensor:
        return F.linear(self._hidden(sequences), self.embedding.weight[1:])

    def _architecture_params(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim, "n_layers": self.n_layers, "dropout": self.dropout,
            "d_state": self.d_state, "d_conv": self.d_conv, "expand": self.expand,
        }
