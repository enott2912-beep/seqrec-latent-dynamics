"""Shared PyTorch components for GRU4Rec and SASRec.

Includes next-item datasets/collation, item/action/temporal embeddings,
causal self-attention, sampled recommendation losses and a common fit/predict
base class. Negative sampling is only used by the training losses.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing_extensions import Self

from src.common.seeding import seed_worker, set_seed
from src.models.base import ModelError, to_sequence_batch
from src.training.loop import (
    LOSS_MODES,
    TrainingConfig,
    TrainingHistory,
    train_model,
)


def shift_sequences(sequences: torch.Tensor) -> torch.Tensor:
    """Map 0-based item ids to 1-based ids; negative ids become padding 0."""

    return torch.where(sequences >= 0, sequences + 1, torch.zeros_like(sequences))


def sequence_lengths(sequences: torch.Tensor) -> torch.Tensor:
    return (sequences >= 0).sum(dim=1).clamp_min(1)


def select_last(hidden: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    if hidden.dim() != 3:
        raise ModelError("hidden states must have shape [batch, length, dim]")
    index = (lengths.clamp(min=1, max=hidden.size(1)) - 1).long()
    rows = torch.arange(hidden.size(0), device=hidden.device)
    return hidden[rows, index]


def make_next_item_examples(
    sequences: Sequence[np.ndarray],
    *,
    min_history: int = 1,
    max_history_len: int | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Expand sequences into every ``(history, next item)`` pair."""

    if min_history < 1:
        raise ModelError("min_history must be positive")
    if max_history_len is not None and max_history_len < 1:
        raise ModelError("max_history_len must be positive")

    histories: list[np.ndarray] = []
    targets: list[int] = []
    for sequence in sequences:
        array = np.asarray(sequence, dtype=np.int64)
        for end in range(min_history, array.size):
            start = max(0, end - max_history_len) if max_history_len is not None else 0
            histories.append(array[start:end])
            targets.append(int(array[end]))
    if not histories:
        raise ModelError("No next-item examples could be built from the sequences")
    return histories, np.asarray(targets, dtype=np.int64)


class NextItemDataset(Dataset):
    def __init__(self, histories: Sequence[np.ndarray], targets: Sequence[int]) -> None:
        if len(histories) != len(targets):
            raise ModelError("histories and targets must have the same length")
        if not histories:
            raise ModelError("dataset is empty")
        self.histories = [np.asarray(history, dtype=np.int64) for history in histories]
        self.targets = np.asarray(targets, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.histories)

    def __getitem__(self, index: int) -> tuple[np.ndarray, int]:
        return self.histories[index], int(self.targets[index])


def collate_next_items(batch: Sequence[tuple[np.ndarray, int]]) -> dict[str, torch.Tensor]:
    max_length = max(len(history) for history, _ in batch)
    sequences = torch.full((len(batch), max_length), -1, dtype=torch.long)
    lengths = torch.empty(len(batch), dtype=torch.long)
    targets = torch.empty(len(batch), dtype=torch.long)
    for row, (history, target) in enumerate(batch):
        size = len(history)
        sequences[row, :size] = torch.from_numpy(history)
        lengths[row] = max(size, 1)
        targets[row] = target
    return {"sequences": sequences, "lengths": lengths, "targets": targets}


def pad_histories(
    histories: Sequence[Sequence[int]],
    *,
    max_length: int | None = None,
) -> dict[str, torch.Tensor]:
    arrays = []
    for history in histories:
        array = np.asarray(history, dtype=np.int64)
        if max_length is not None:
            array = array[-max_length:]
        if array.size == 0:
            array = np.asarray([-1], dtype=np.int64)
        arrays.append(array)
    pairs = [(array, 0) for array in arrays]
    return collate_next_items(pairs)


def build_next_item_loader(
    histories: Sequence[np.ndarray],
    targets: Sequence[int],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
) -> DataLoader:
    dataset = NextItemDataset(histories, targets)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        collate_fn=collate_next_items,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )


def causal_mask(length: int, device: torch.device) -> torch.Tensor:
    """Boolean mask where ``True`` marks positions that must be masked out."""

    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)


class TemporalFeatureEncoder(nn.Module):
    """Project engineered time features (log Δt, absolute time, ...)."""

    def __init__(self, hidden_dim: int, n_features: int) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ModelError("hidden_dim must be positive")
        if n_features < 1:
            raise ModelError("n_features must be positive")
        self.n_features = n_features
        self.projection = nn.Linear(n_features, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.dim() != 3 or features.size(-1) != self.n_features:
            raise ModelError(f"temporal features must have shape [B, L, {self.n_features}]")
        return self.norm(self.projection(features))


class TokenEmbedding(nn.Module):
    """Item embedding plus optional action and temporal feature embeddings."""

    def __init__(
        self,
        n_items: int,
        hidden_dim: int,
        *,
        n_actions: int = 0,
        temporal_dim: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_items < 1:
            raise ModelError("n_items must be positive")
        self.item_embedding = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        self.action_embedding = (
            nn.Embedding(n_actions + 1, hidden_dim, padding_idx=0) if n_actions > 0 else None
        )
        self.temporal_encoder = (
            TemporalFeatureEncoder(hidden_dim, temporal_dim) if temporal_dim > 0 else None
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        sequences: torch.Tensor,
        actions: torch.Tensor | None = None,
        temporal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embedded = self.item_embedding(shift_sequences(sequences))
        if self.action_embedding is not None:
            if actions is None:
                raise ModelError("actions are required by this embedding")
            embedded = embedded + self.action_embedding(shift_sequences(actions))
        if self.temporal_encoder is not None:
            if temporal is None:
                raise ModelError("temporal features are required by this embedding")
            embedded = embedded + self.temporal_encoder(temporal)
        return self.dropout(self.norm(embedded))


class CausalSelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_dim < 1 or n_heads < 1 or hidden_dim % n_heads != 0:
            raise ModelError("hidden_dim must be divisible by a positive n_heads")
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, _ = values.shape
        q, k, v = self.qkv(values).chunk(3, dim=-1)
        q = q.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(
            causal_mask(length, values.device), torch.finfo(scores.dtype).min
        )
        if lengths is not None:
            positions = torch.arange(length, device=values.device).unsqueeze(0)
            valid = positions < lengths.clamp(min=1, max=length).unsqueeze(1)
            scores = scores.masked_fill(~valid[:, None, None, :], torch.finfo(scores.dtype).min)

        attention = self.attention_dropout(torch.softmax(scores, dim=-1))
        context = (attention @ v).transpose(1, 2).reshape(batch, length, self.hidden_dim)
        return self.output_dropout(self.out(context))


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.attention = CausalSelfAttention(hidden_dim, n_heads, dropout)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        values = values + self.dropout(self.attention(self.norm_attention(values), lengths))
        return values + self.dropout(self.ffn(self.norm_ffn(values)))


def sample_negatives(
    targets: torch.Tensor,
    n_items: int,
    n_negatives: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if n_items < 2:
        raise ModelError("negative sampling requires at least two items")
    if n_negatives < 1:
        raise ModelError("n_negatives must be positive")
    offsets = torch.randint(
        1,
        n_items,
        (targets.numel(), n_negatives),
        device=targets.device,
        generator=generator,
    )
    return (targets.unsqueeze(1) + offsets) % n_items


class RecommendationLoss(nn.Module):
    """CE, BPR or sampled-softmax (top-k) training objective."""

    def __init__(
        self,
        mode: str,
        n_items: int,
        *,
        n_negatives: int = 100,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        normalized = mode.strip().lower()
        if normalized not in LOSS_MODES:
            raise ModelError(f"Unsupported loss mode: {mode!r}")
        if n_items < 1:
            raise ModelError("n_items must be positive")
        if temperature <= 0:
            raise ModelError("temperature must be positive")
        if normalized != "ce" and normalized != "cross_entropy" and n_items < 2:
            raise ModelError("pairwise/sampled losses require at least two items")
        if normalized in {"bpr", "topk", "sampled_softmax"} and n_negatives < 1:
            raise ModelError("n_negatives must be positive")
        self.mode = "ce" if normalized == "cross_entropy" else normalized
        self.n_items = n_items
        self.n_negatives = n_negatives
        self.temperature = temperature
        self.generator = generator

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 2 or logits.size(1) != self.n_items:
            raise ModelError(f"logits must have shape [B, {self.n_items}]")
        if targets.dim() != 1 or targets.size(0) != logits.size(0):
            raise ModelError("targets must have shape [B]")
        scaled = logits / self.temperature
        if self.mode == "ce":
            return F.cross_entropy(scaled, targets)

        negatives = sample_negatives(
            targets,
            self.n_items,
            self.n_negatives,
            generator=self.generator,
        )
        positive = scaled.gather(1, targets.unsqueeze(1))
        negative = scaled.gather(1, negatives)
        if self.mode == "bpr":
            return -F.logsigmoid(positive - negative).mean()
        combined = torch.cat([positive, negative], dim=1)
        labels = torch.zeros(combined.size(0), dtype=torch.long, device=combined.device)
        return F.cross_entropy(combined, labels)


class TorchSequenceRecommender(nn.Module):
    """Common fit/predict/encode API for neural sequence models."""

    name = "torch"

    def __init__(
        self,
        n_items: int | None,
        *,
        loss: str = "ce",
        n_negatives: int = 100,
        temperature: float = 1.0,
        max_seq_len: int = 200,
        n_actions: int = 0,
        temporal_dim: int = 0,
        training_config: TrainingConfig | None = None,
    ) -> None:
        super().__init__()
        if max_seq_len < 1:
            raise ModelError("max_seq_len must be positive")
        if n_items is not None and n_items < 1:
            raise ModelError("n_items must be positive")
        self.n_items = int(n_items) if n_items is not None else None
        self.loss_mode = loss
        self.n_negatives = n_negatives
        self.temperature = temperature
        self.max_seq_len = max_seq_len
        self.n_actions = n_actions
        self.temporal_dim = temporal_dim
        self.training_config = training_config or TrainingConfig()
        self.training_history_: TrainingHistory | None = None
        self._built = False

    def _build_layers(self) -> None:
        raise NotImplementedError

    def _ensure_built(self, n_items: int | None) -> None:
        if n_items is not None:
            if self.n_items is None:
                self.n_items = int(n_items)
            elif int(n_items) > self.n_items:
                if self._built:
                    raise ModelError(
                        f"Train data contains item {int(n_items) - 1}, "
                        f"but the model was built for {self.n_items} items"
                    )
                self.n_items = int(n_items)
        if self.n_items is None:
            raise ModelError("n_items must be provided or inferred from training data")
        if not self._built:
            self._build_layers()
            self._built = True

    def _split_sequences(
        self, sequences: Sequence[np.ndarray]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if len(sequences) < 2 or self.training_config.validation_fraction == 0:
            return list(sequences), []
        rng = np.random.default_rng(self.training_config.seed)
        order = rng.permutation(len(sequences))
        n_val = max(1, round(len(sequences) * self.training_config.validation_fraction))
        n_val = min(n_val, len(sequences) - 1)
        val_indices = set(int(index) for index in order[:n_val])
        train = [sequence for index, sequence in enumerate(sequences) if index not in val_indices]
        val = [sequence for index, sequence in enumerate(sequences) if index in val_indices]
        return train, val

    def _prepare_training_sequences(self, sequences: Sequence[np.ndarray]) -> None:
        """Fit optional input statistics after the validation split."""

    def fit(
        self,
        train: Any,
        val: Any | None = None,
        *,
        n_items: int | None = None,
        config: TrainingConfig | None = None,
        validation_score: Callable[[], float] | None = None,
        resume_validation_training: bool = False,
    ) -> Self:
        if config is not None:
            self.training_config = config
        set_seed(self.training_config.seed, check_hash_seed=False)

        train_batch = to_sequence_batch(train, n_items=n_items)
        self._ensure_built(train_batch.n_items)

        if val is not None:
            val_batch = to_sequence_batch(val, n_items=self.n_items)
            train_sequences = list(train_batch.sequences)
            val_sequences = list(val_batch.sequences)
        else:
            train_sequences, val_sequences = self._split_sequences(list(train_batch.sequences))

        self._prepare_training_sequences(train_sequences)
        train_histories, train_targets = make_next_item_examples(
            train_sequences,
            max_history_len=self.max_seq_len,
        )
        val_histories, val_targets = (
            make_next_item_examples(val_sequences, max_history_len=self.max_seq_len)
            if val_sequences
            else ([], np.empty(0, dtype=np.int64))
        )

        train_loader = build_next_item_loader(
            train_histories,
            train_targets,
            batch_size=self.training_config.batch_size,
            shuffle=True,
            seed=self.training_config.seed,
            num_workers=self.training_config.num_workers,
        )
        val_loader = (
            build_next_item_loader(
                val_histories,
                val_targets,
                batch_size=self.training_config.batch_size,
                shuffle=False,
                seed=self.training_config.seed,
                num_workers=self.training_config.num_workers,
            )
            if len(val_histories) > 0
            else None
        )
        loss_fn = RecommendationLoss(
            self.loss_mode,
            int(self.n_items),
            n_negatives=self.n_negatives,
            temperature=self.temperature,
        )
        self.training_history_ = train_model(
            self,
            train_loader,
            val_loader,
            loss_fn,
            self.training_config,
            validation_score=validation_score,
            resume_validation_training=resume_validation_training,
        )
        self.eval()
        return self

    def predict_scores_batch(self, histories: Sequence[Sequence[int]]) -> np.ndarray:
        if not self._built or self.n_items is None:
            raise ModelError("Model must be fit before prediction")
        if not histories:
            raise ModelError("At least one history is required")
        self._check_histories(histories)
        batch = pad_histories(histories, max_length=self.max_seq_len)
        device = next(self.parameters()).device
        self.eval()
        with torch.no_grad():
            logits = self(
                batch["sequences"].to(device),
                batch["lengths"].to(device),
            )
        return logits.cpu().numpy()

    def predict_scores(self, history: Sequence[int]) -> np.ndarray:
        if not self._built or self.n_items is None:
            raise ModelError("Model must be fit before prediction")
        array = np.asarray(history, dtype=np.int64)
        if array.size and (array.min() < 0 or array.max() >= self.n_items):
            raise ModelError("history contains item ids outside the catalog")
        return self.predict_scores_batch([array.tolist()])[0]

    def _check_histories(self, histories: Sequence[Sequence[int]]) -> None:
        if self.n_items is None:
            raise ModelError("Model must be fit before prediction")
        for history in histories:
            array = np.asarray(history, dtype=np.int64)
            if array.size and (array.min() < 0 or array.max() >= self.n_items):
                raise ModelError("history contains item ids outside the catalog")

    def encode(self, history: Sequence[int]) -> np.ndarray:
        if not self._built or self.n_items is None:
            raise ModelError("Model must be fit before encoding")
        self._check_histories([history])
        batch = pad_histories([history], max_length=self.max_seq_len)
        device = next(self.parameters()).device
        self.eval()
        with torch.no_grad():
            hidden = self.encode_last(
                batch["sequences"].to(device),
                batch["lengths"].to(device),
            )
        return hidden.cpu().numpy()[0]

    def encode_last(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def predict_state(self, history: Sequence[int]) -> int:
        raise ModelError("Neural models have no discrete states; use encode() instead")

    def get_params(self) -> dict[str, Any]:
        payload = {
            "name": self.name,
            "n_items": self.n_items,
            "loss": self.loss_mode,
            "n_negatives": self.n_negatives,
            "temperature": self.temperature,
            "max_seq_len": self.max_seq_len,
            "n_actions": self.n_actions,
            "temporal_dim": self.temporal_dim,
            "training": self.training_config.as_dict(),
        }
        payload.update(self._architecture_params())
        return payload

    def _architecture_params(self) -> dict[str, Any]:
        return {}

    @property
    def n_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def is_built(self) -> bool:
        return self._built

    @property
    def checkpoint_path(self) -> Path | None:
        return self.training_config.checkpoint_path


__all__ = [
    "CausalSelfAttention",
    "NextItemDataset",
    "RecommendationLoss",
    "TemporalFeatureEncoder",
    "TokenEmbedding",
    "TorchSequenceRecommender",
    "TransformerBlock",
    "build_next_item_loader",
    "causal_mask",
    "collate_next_items",
    "make_next_item_examples",
    "pad_histories",
    "sample_negatives",
    "select_last",
    "sequence_lengths",
    "shift_sequences",
]
