from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from src.training.loop import (
    CsvLogger,
    EarlyStopping,
    EpochRecord,
    TrainingConfig,
    TrainingError,
    evaluate_loss,
    load_checkpoint,
    save_checkpoint,
    train_model,
)
from torch.utils.data import DataLoader, Dataset


class _DictDataset(Dataset):
    def __init__(self, size: int = 16) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        del index
        return {
            "sequences": torch.tensor([0, 1, 2], dtype=torch.long),
            "lengths": torch.tensor(3, dtype=torch.long),
            "targets": torch.tensor(0, dtype=torch.long),
        }


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        del lengths
        first = self.scale.expand(sequences.size(0), 1)
        return torch.cat([first, -first], dim=1)


def _config(tmp_path: Path, **overrides: object) -> TrainingConfig:
    params = {
        "epochs": 2,
        "batch_size": 4,
        "lr": 0.1,
        "grad_clip": 1.0,
        "patience": 2,
        "seed": 42,
        "device": "cpu",
        "checkpoint_dir": tmp_path,
        "checkpoint_name": "model.pt",
        "log_path": tmp_path / "train.csv",
        "restore_best": True,
        "validation_fraction": 0.0,
    }
    params.update(overrides)
    return TrainingConfig(**params)


def test_early_stopping_tracks_patience_and_delta() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.01)
    assert stopper.step(1.0, 1).improved
    first = stopper.step(1.005, 2)
    assert not first.improved and not first.should_stop
    second = stopper.step(1.02, 3)
    assert not second.improved and second.should_stop
    assert stopper.best_epoch == 1

    with pytest.raises(TrainingError):
        EarlyStopping(patience=0)
    with pytest.raises(TrainingError):
        EarlyStopping(mode="invalid")
    with pytest.raises(TrainingError):
        stopper.step(float("nan"))


def test_training_config_validation_and_mapping() -> None:
    config = TrainingConfig.from_mapping({"epochs": 3, "batch_size": 8})
    assert config.epochs == 3 and config.batch_size == 8
    assert config.resolved_device().type in {"cpu", "cuda", "mps"}
    assert config.as_dict()["epochs"] == 3

    with pytest.raises(TrainingError):
        TrainingConfig.from_mapping({"unknown": 1})
    with pytest.raises(TrainingError):
        TrainingConfig(epochs=0)
    with pytest.raises(TrainingError):
        TrainingConfig(patience=0)
    with pytest.raises(TrainingError):
        TrainingConfig(device="tpu")
    with pytest.raises(TrainingError):
        TrainingConfig(validation_fraction=1.0)


def test_csv_logger_appends_rows(tmp_path: Path) -> None:
    path = tmp_path / "epochs.csv"
    with CsvLogger(path) as logger:
        logger.log(EpochRecord(epoch=1, train_loss=1.0, val_loss=2.0, lr=0.1, runtime_sec=0.5))
    with CsvLogger(path) as logger:
        logger.log(EpochRecord(epoch=2, train_loss=0.5, val_loss=1.5, lr=0.1, runtime_sec=0.4))
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "epoch,train_loss,val_loss,lr,runtime_sec"
    assert len(lines) == 3
    assert lines[1].startswith("1,1.0,2.0")


def test_train_model_checkpoints_and_logs(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _DummyModel()
    loader = DataLoader(_DictDataset(), batch_size=4)
    config = _config(tmp_path)
    history = train_model(model, loader, loader, nn.CrossEntropyLoss(), config)

    assert len(history.records) == 2
    assert history.best_epoch in {1, 2}
    assert history.checkpoint_path is not None
    assert history.checkpoint_path.exists()
    last = history.checkpoint_path.with_name("model_last.pt")
    assert last.exists()
    assert (tmp_path / "train.csv").exists()
    assert evaluate_loss(model, loader, nn.CrossEntropyLoss()) > 0

    restored = _DummyModel()
    metadata = load_checkpoint(history.checkpoint_path, model=restored)
    assert metadata["epoch"] in {1, 2}
    assert torch.equal(restored.scale, model.scale)


def test_save_and_load_checkpoint_with_optimizer(tmp_path: Path) -> None:
    model = _DummyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    path = save_checkpoint(
        tmp_path / "checkpoint.pt",
        model,
        optimizer=optimizer,
        epoch=4,
        config=_config(tmp_path),
        extra={"note": "ok"},
    )
    restored = _DummyModel()
    optimizer2 = torch.optim.Adam(restored.parameters(), lr=0.01)
    metadata = load_checkpoint(path, model=restored, optimizer=optimizer2)
    assert metadata["epoch"] == 4
    assert metadata["extra"] == {"note": "ok"}
    assert torch.equal(restored.scale, model.scale)

    with pytest.raises(TrainingError):
        load_checkpoint(tmp_path / "missing-model-file.pt")


def test_validation_score_selects_checkpoint_and_is_logged(tmp_path: Path) -> None:
    model = _DummyModel()
    loader = DataLoader(_DictDataset(4), batch_size=4)
    scores = iter((0.2, 0.4, 0.3))
    history = train_model(
        model, loader, loader, nn.CrossEntropyLoss(), _config(tmp_path, epochs=3),
        validation_score=lambda: next(scores),
    )

    assert history.best_epoch == 2
    assert [record.val_score for record in history.records] == [0.2, 0.4, 0.3]
    assert load_checkpoint(tmp_path / "model.pt")["extra"]["val_score"] == 0.4
    assert load_checkpoint(tmp_path / "model_last.pt")["epoch"] == 3
    assert (tmp_path / "train.csv").read_text().splitlines()[0].endswith("val_score")


def test_validation_training_resumes_optimizer_and_epoch_history(tmp_path: Path) -> None:
    loader = DataLoader(_DictDataset(4), batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(7))
    loss = nn.CrossEntropyLoss()
    scores = iter((0.2, 0.3))
    train_model(
        _DummyModel(), loader, loader, loss, _config(tmp_path, epochs=2),
        validation_score=lambda: next(scores), resume_validation_training=True,
    )
    resumed = _DummyModel()
    history = train_model(
        resumed, loader, loader, loss, _config(tmp_path, epochs=3),
        validation_score=lambda: 0.4, resume_validation_training=True,
    )
    assert [row.epoch for row in history.records] == [1, 2, 3]
    assert history.best_epoch == 3
    saved = torch.load(tmp_path / "model_last.pt", weights_only=False)
    assert next(iter(saved["optimizer_state"]["state"].values()))["step"] == 3
    assert len((tmp_path / "train.csv").read_text().splitlines()) == 4
