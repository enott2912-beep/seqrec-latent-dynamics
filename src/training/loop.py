"""Deterministic training loop for neural sequential recommenders.

The loop provides early stopping on validation loss, gradient clipping,
best/last checkpoints, one CSV logger and deterministic seeding. It is generic
over any ``nn.Module`` whose forward signature is
``model(sequences, lengths, **optional_features)``.
"""

from __future__ import annotations

import csv
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common.paths import resolve_path
from src.common.seeding import set_seed

LOSS_MODES = ("ce", "cross_entropy", "bpr", "topk", "sampled_softmax")


class TrainingError(ValueError):
    """Raised for invalid training setup or non-finite losses."""


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    patience: int = 3
    min_delta: float = 1e-4
    seed: int = 42
    device: str = "auto"
    num_workers: int = 0
    checkpoint_dir: str | Path | None = None
    checkpoint_name: str = "model.pt"
    log_path: str | Path | None = None
    restore_best: bool = True
    validation_fraction: float = 0.1

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise TrainingError("epochs must be positive")
        if self.batch_size < 1:
            raise TrainingError("batch_size must be positive")
        if self.lr <= 0:
            raise TrainingError("lr must be positive")
        if self.weight_decay < 0:
            raise TrainingError("weight_decay must be non-negative")
        if self.grad_clip < 0:
            raise TrainingError("grad_clip must be non-negative")
        if self.patience < 1:
            raise TrainingError("patience must be positive")
        if self.min_delta < 0:
            raise TrainingError("min_delta must be non-negative")
        if self.seed < 0:
            raise TrainingError("seed must be non-negative")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise TrainingError(f"Unsupported device: {self.device!r}")
        if self.num_workers < 0:
            raise TrainingError("num_workers must be non-negative")
        if not 0.0 <= self.validation_fraction < 1.0:
            raise TrainingError("validation_fraction must be in [0, 1)")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> TrainingConfig:
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise TrainingError(f"Unknown training keys: {', '.join(unknown)}")
        return cls(**dict(mapping))

    def resolved_device(self) -> torch.device:
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise TrainingError("CUDA was requested but is not available")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise TrainingError("MPS was requested but is not available")
        return torch.device(self.device)

    @property
    def checkpoint_path(self) -> Path | None:
        if self.checkpoint_dir is None:
            return None
        return resolve_path(Path(self.checkpoint_dir) / self.checkpoint_name)

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            payload[item.name] = str(value) if isinstance(value, Path) else value
        return payload


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    val_loss: float | None
    lr: float
    runtime_sec: float
    val_score: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "lr": self.lr,
            "runtime_sec": self.runtime_sec,
            "val_score": self.val_score,
        }


@dataclass(frozen=True)
class EarlyStopState:
    improved: bool
    should_stop: bool


class EarlyStopping:
    """Track validation improvements with ``patience`` and ``min_delta``."""

    def __init__(self, patience: int = 3, min_delta: float = 0.0, mode: str = "min") -> None:
        if patience < 1:
            raise TrainingError("patience must be positive")
        if min_delta < 0:
            raise TrainingError("min_delta must be non-negative")
        if mode not in {"min", "max"}:
            raise TrainingError("mode must be 'min' or 'max'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_value: float | None = None
        self.best_epoch: int | None = None
        self.wait = 0

    def step(self, value: float, epoch: int | None = None) -> EarlyStopState:
        if value != value:
            raise TrainingError("Early stopping received NaN")
        if self.best_value is None:
            improved = True
        elif self.mode == "min":
            improved = value < self.best_value - self.min_delta
        else:
            improved = value > self.best_value + self.min_delta

        if improved:
            self.best_value = float(value)
            self.best_epoch = epoch
            self.wait = 0
            return EarlyStopState(improved=True, should_stop=False)

        self.wait += 1
        return EarlyStopState(improved=False, should_stop=self.wait >= self.patience)


@dataclass
class TrainingHistory:
    records: list[EpochRecord]
    best_epoch: int | None
    best_val_loss: float | None
    stopped_early: bool
    checkpoint_path: Path | None
    restored_best: bool

    @property
    def train_losses(self) -> list[float]:
        return [record.train_loss for record in self.records]

    @property
    def val_losses(self) -> list[float | None]:
        return [record.val_loss for record in self.records]

    def as_rows(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self.records]


class CsvLogger:
    """Append one row per epoch to a CSV file."""

    FIELDS = ("epoch", "train_loss", "val_loss", "lr", "runtime_sec")

    def __init__(self, path: str | Path, *, log_score: bool = False) -> None:
        self.path = resolve_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: TextIO = self.path.open("a", encoding="utf-8", newline="")
        columns = (*self.FIELDS, "val_score") if log_score else self.FIELDS
        self._writer = csv.DictWriter(self._handle, fieldnames=columns, extrasaction="ignore")
        if self.path.stat().st_size == 0:
            self._writer.writeheader()
            self._handle.flush()

    def log(self, record: EpochRecord) -> None:
        self._writer.writerow(record.as_dict())
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> CsvLogger:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    config: TrainingConfig | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    destination = resolve_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state": model.state_dict(),
        "epoch": epoch,
        "config": config.as_dict() if config is not None else None,
        "extra": dict(extra) if extra is not None else None,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    pending = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, pending)
    pending.replace(destination)
    return destination


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    resolved = resolve_path(path)
    if not resolved.exists():
        raise TrainingError(f"Checkpoint not found: {resolved}")
    payload = torch.load(
        resolved,
        map_location=map_location,
        weights_only=False,
    )
    if not isinstance(payload, Mapping) or "model_state" not in payload:
        raise TrainingError(f"Not a training checkpoint: {path}")
    if model is not None:
        model.load_state_dict(payload["model_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return {
        key: value
        for key, value in payload.items()
        if key not in {"model_state", "optimizer_state"}
    }


def _batch_kwargs(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for key in ("actions", "temporal"):
        value = batch.get(key)
        if value is not None:
            kwargs[key] = value.to(device)
    return kwargs


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
) -> float:
    model.train()
    total = 0.0
    count = 0
    for batch in loader:
        sequences = batch["sequences"].to(device)
        lengths = batch["lengths"].to(device)
        targets = batch["targets"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(sequences, lengths, **_batch_kwargs(batch, device))
        loss = loss_fn(logits, targets)
        if not torch.isfinite(loss):
            raise TrainingError(f"Non-finite training loss: {loss.item()}")
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += float(loss.detach()) * targets.size(0)
        count += targets.size(0)
    if count == 0:
        raise TrainingError("Training loader produced no examples")
    return total / count


def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device | str = "cpu",
) -> float:
    resolved = torch.device(device)
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            sequences = batch["sequences"].to(resolved)
            lengths = batch["lengths"].to(resolved)
            targets = batch["targets"].to(resolved)
            logits = model(sequences, lengths, **_batch_kwargs(batch, resolved))
            loss = loss_fn(logits, targets)
            total += float(loss) * targets.size(0)
            count += targets.size(0)
    if count == 0:
        raise TrainingError("Validation loader produced no examples")
    return total / count


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    loss_fn: nn.Module,
    config: TrainingConfig,
    *,
    checkpoint_path: str | Path | None = None,
    logger: CsvLogger | None = None,
    validation_score: Callable[[], float] | None = None,
    resume_validation_training: bool = False,
) -> TrainingHistory:
    """Train *model* and return the epoch history and best checkpoint."""

    set_seed(config.seed, check_hash_seed=False)
    device = config.resolved_device()
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    path = resolve_path(checkpoint_path) if checkpoint_path is not None else config.checkpoint_path
    last_path = None
    if path is not None:
        last_path = path.with_name(f"{path.stem}_last{path.suffix}")

    early = (
        EarlyStopping(
            patience=config.patience, min_delta=config.min_delta,
            mode="max" if validation_score is not None else "min",
        )
        if val_loader is not None or validation_score is not None
        else None
    )
    records: list[EpochRecord] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch: int | None = None
    best_val: float | None = None
    stopped_early = False

    if resume_validation_training:
        if validation_score is None or last_path is None:
            raise TrainingError("Resumable training requires a validation score and checkpoint directory")
        if last_path.is_file():
            saved = load_checkpoint(last_path, model=model, optimizer=optimizer, map_location=device)
            extra = saved["extra"]
            state = extra.get("continuation")
            if state is None or early is None:
                raise TrainingError("Checkpoint does not contain validation continuation state")
            records = [EpochRecord(**row) for row in state["records"]]
            best_state = state["best_state"]
            best_val = state["best_val_loss"]
            best_epoch = early.best_epoch = state["best_epoch"]
            early.best_value = state["best_score"]
            early.wait = state["wait"]
            stopped_early = early.wait >= early.patience
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"].cpu())
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device)
            if train_loader.generator is not None:
                train_loader.generator.set_state(state["loader_rng"].cpu())

    own_logger = logger is None and config.log_path is not None
    active_logger = logger
    if own_logger and config.log_path is not None:
        if resume_validation_training:
            resolve_path(config.log_path).unlink(missing_ok=True)
        active_logger = CsvLogger(config.log_path, log_score=validation_score is not None)
        for record in records:
            active_logger.log(record)

    try:
        start = records[-1].epoch + 1 if records else 1
        end = start if stopped_early else config.epochs + 1
        for epoch in range(start, end):
            started = time.perf_counter()
            train_loss = _train_epoch(
                model,
                train_loader,
                loss_fn,
                optimizer,
                device,
                config.grad_clip,
            )
            val_loss = (
                evaluate_loss(model, val_loader, loss_fn, device)
                if val_loader is not None
                else None
            )
            runtime = time.perf_counter() - started
            score = validation_score() if validation_score is not None else None
            monitored = score if validation_score is not None else val_loss
            record = EpochRecord(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                lr=float(optimizer.param_groups[0]["lr"]),
                runtime_sec=runtime,
                val_score=score,
            )
            records.append(record)
            if active_logger is not None:
                active_logger.log(record)

            if early is not None and monitored is not None:
                outcome = early.step(monitored, epoch)
                if outcome.improved:
                    best_val = val_loss
                    best_epoch = epoch
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    if path is not None:
                        save_checkpoint(
                            path,
                            model,
                            optimizer=optimizer,
                            epoch=epoch,
                            config=config,
                            extra={"val_loss": val_loss, "val_score": score},
                        )
                if validation_score is not None and early.wait == 5:
                    for group in optimizer.param_groups:
                        group["lr"] *= 0.5
                if validation_score is not None and last_path is not None:
                    extra: dict[str, Any] = {"val_loss": val_loss, "val_score": score}
                    if resume_validation_training:
                        extra["continuation"] = {
                            "records": [row.as_dict() for row in records],
                            "best_state": best_state, "best_val_loss": best_val,
                            "best_epoch": best_epoch, "best_score": early.best_value, "wait": early.wait,
                            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                            "loader_rng": train_loader.generator.get_state()
                            if train_loader.generator is not None else None,
                        }
                    save_checkpoint(
                        last_path, model, optimizer=optimizer, epoch=epoch, config=config,
                        extra=extra,
                    )
                if outcome.should_stop:
                    stopped_early = True
                    break
            elif path is not None:
                best_epoch = epoch
                best_val = val_loss
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
                save_checkpoint(
                    path,
                    model,
                    optimizer=optimizer,
                    epoch=epoch,
                    config=config,
                    extra={"val_loss": val_loss},
                )
    finally:
        if own_logger and active_logger is not None:
            active_logger.close()

    if last_path is not None and validation_score is None:
        save_checkpoint(
            last_path,
            model,
            optimizer=optimizer,
            epoch=records[-1].epoch if records else None,
            config=config,
            extra={"val_loss": records[-1].val_loss if records else None},
        )

    restored = False
    if config.restore_best and best_state is not None:
        model.load_state_dict(best_state)
        restored = True

    return TrainingHistory(
        records=records,
        best_epoch=best_epoch,
        best_val_loss=best_val,
        stopped_early=stopped_early,
        checkpoint_path=path,
        restored_best=restored,
    )
