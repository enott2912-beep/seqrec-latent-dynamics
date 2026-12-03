PYTHON ?= python3
VENV ?= myvenv
BIN := $(VENV)/bin
CONFIG ?= configs/base.yaml
SYNTH_CONFIG ?= configs/synthetic/easy.yaml
SEED ?= 42

.PHONY: setup lint format test smoke synth exp-main bench-e1-cpu exp-% clean

setup: $(BIN)/python
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -e ".[dev]"
	$(BIN)/python -c "from src.common.paths import ensure_project_dirs; ensure_project_dirs()"

$(BIN)/python:
	$(PYTHON) -m venv $(VENV)

lint:
	$(BIN)/python -m ruff check src tests experiments
	$(BIN)/python -m black --check src tests experiments

format:
	$(BIN)/python -m ruff check --fix src tests experiments
	$(BIN)/python -m black src tests experiments

test:
	$(BIN)/python -m pytest

# Data-layer smoke run: exercises preprocessing, GTS and the results contract.
smoke:
	$(BIN)/python -m experiments.e0_smoke --config $(CONFIG) --seed $(SEED)

# Synthetic dataset: `make synth` (easy), `make synth SYNTH_CONFIG=configs/synthetic/hard.yaml`.
synth:
	$(BIN)/python -m src.synthetic.generator --config $(SYNTH_CONFIG) --seed $(SEED)

exp-main:
	$(BIN)/python -m experiments.e1_synthetic --resume
	$(BIN)/python -m experiments.e1_report

bench-e1-cpu:
	$(BIN)/python -m experiments.e1_synthetic --config configs/experiments/e1_cpu.yaml --resume
	$(BIN)/python -m experiments.e1_report --config configs/experiments/e1_cpu.yaml
	$(BIN)/python -m experiments.e1_synthetic --config configs/experiments/e1_cpu_grid.yaml --resume
	$(BIN)/python -m experiments.e1_report --config configs/experiments/e1_cpu_grid.yaml
	$(BIN)/python -m experiments.e1_synthetic --config configs/experiments/e1_cpu_val75.yaml --resume
	$(BIN)/python -m experiments.e1_report --config configs/experiments/e1_cpu_val75.yaml --compare-to results/tables/e1_cpu/e1_benchmark

# For modules accepting --config and --seed, for example `make exp-e0_smoke`.
exp-%:
	$(BIN)/python -m experiments.$* --config $(CONFIG) --seed $(SEED)

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
