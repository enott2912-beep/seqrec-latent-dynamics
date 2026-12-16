"""A recurrent recommender whose prediction error controls state switching."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from src.models.base import ModelError
from src.models.nn_common import TokenEmbedding, TorchSequenceRecommender, pad_histories
from src.training.loop import TrainingConfig


class PredictionSwitch(TorchSequenceRecommender):
    name = "prediction_switch"

    def __init__(
        self,
        n_items: int | None = None,
        *,
        hidden_dim: int = 64,
        n_states: int = 4,
        dropout: float = 0.1,
        max_seq_len: int = 50,
        prediction_feedback: bool = True,
        training_config: TrainingConfig | None = None,
    ) -> None:
        super().__init__(n_items, max_seq_len=max_seq_len, training_config=training_config)
        if hidden_dim < 1 or n_states < 2:
            raise ModelError("hidden_dim must be positive and n_states must be at least two")
        self.hidden_dim = hidden_dim
        self.n_states = n_states
        self.dropout = dropout
        self.prediction_feedback = prediction_feedback

    def _build_layers(self) -> None:
        assert self.n_items is not None
        self.embedding = TokenEmbedding(self.n_items, self.hidden_dim, dropout=self.dropout)
        self.switch = nn.Linear(2 * self.hidden_dim + 2, 1)
        self.state_evidence = nn.Linear(self.hidden_dim, self.n_states)
        self.transition_logits = nn.Parameter(2 * torch.eye(self.n_states))
        self.state_decay = nn.Parameter(torch.ones(self.n_states, self.hidden_dim))
        self.state_write = nn.Parameter(torch.empty(self.n_states, self.hidden_dim))
        nn.init.normal_(self.state_write, mean=1.0, std=0.1)
        self.output = nn.Linear(self.hidden_dim + self.n_states, self.n_items, bias=False)
        self.repeat_weights = nn.Parameter(torch.zeros(2))
        nn.init.zeros_(self.output.weight)
        self.register_buffer("log_popularity", torch.zeros(self.n_items).log_softmax(dim=0))

    def _prepare_training_sequences(self, sequences: Sequence[np.ndarray]) -> None:
        assert self.n_items is not None
        counts = np.bincount(np.concatenate(sequences), minlength=self.n_items) + 1
        self.log_popularity.copy_(
            torch.as_tensor(np.log(counts / counts.sum()), device=self.log_popularity.device)
        )

    def _trace(
        self, sequences: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.is_built:
            raise ModelError("PredictionSwitch must be fit or built before forward")
        batch_size = sequences.size(0)
        embedded = self.embedding(sequences)
        memory = embedded.new_zeros(batch_size, self.hidden_dim)
        state = embedded.new_full((batch_size, self.n_states), 1 / self.n_states)
        scores = self.log_popularity.expand(batch_size, -1)
        transitions = self.transition_logits.softmax(dim=-1)
        decay = self.state_decay.sigmoid()
        positions = torch.arange(sequences.size(1), device=sequences.device)
        switches = []

        for step, event in enumerate(embedded.unbind(dim=1)):
            item = sequences[:, step : step + 1]
            active = item.ge(0)
            item = item.clamp_min(0)
            if self.prediction_feedback:
                log_probability = scores.gather(1, item) - scores.logsumexp(dim=-1, keepdim=True)
                surprise = -log_probability
                relative_surprise = self.log_popularity[item] - log_probability
                feedback = torch.cat((surprise, relative_surprise), dim=-1)
            else:
                feedback = event.new_zeros(batch_size, 2)

            change = self.switch(torch.cat((event, memory, feedback), dim=-1)).sigmoid()
            change = change * active
            predicted_state = (state @ transitions).clamp_min(1e-8).log()
            proposed_state = (predicted_state + self.state_evidence(event)).softmax(dim=-1)
            state = torch.lerp(state, proposed_state, change)
            proposed_memory = (1 - change) * (state @ decay) * memory
            proposed_memory = proposed_memory + (state @ self.state_write) * event.tanh()
            memory = torch.where(active, proposed_memory, memory)
            switches.append(change.squeeze(-1))

            prefix = sequences[:, : step + 1]
            # Summed occurrence contributions encode frequency and recency.
            recency = 1.0 / (step + 1 - positions[: step + 1])
            repeat = self.repeat_weights[0] + self.repeat_weights[1] * recency
            next_scores = self.log_popularity + self.output(torch.cat((memory, state), dim=-1))
            next_scores = next_scores.scatter_add(
                1, prefix.clamp_min(0), repeat * prefix.ge(0)
            )
            scores = torch.where(active, next_scores, scores)

        return scores, memory, state, torch.stack(switches, dim=1)

    def forward(
        self, sequences: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._trace(sequences)[0]

    def encode_last(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self._trace(sequences)[1]

    @torch.no_grad()
    def predict_dynamics(self, history: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return the final regime distribution and one switch score per retained event."""
        if not self.is_built:
            raise ModelError("PredictionSwitch must be fit before prediction")
        self._check_histories([history])
        batch = pad_histories([history], max_length=self.max_seq_len)
        self.eval()
        device = self.log_popularity.device
        _, _, state, switches = self._trace(batch["sequences"].to(device))
        length = min(len(history), self.max_seq_len)
        return state[0].cpu().numpy(), switches[0, :length].cpu().numpy()

    def predict_state(self, history: Sequence[int]) -> int:
        return int(self.predict_dynamics(history)[0].argmax())

    def _architecture_params(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "n_states": self.n_states,
            "dropout": self.dropout,
            "prediction_feedback": self.prediction_feedback,
        }
