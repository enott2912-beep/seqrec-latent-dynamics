PYTHON ?= python3
VENV ?= myvenv
BIN := $(VENV)/bin
CONFIG ?= configs/base.yaml
SYNTH_CONFIG ?= configs/synthetic/easy.yaml
SEED ?= 42

.PHONY: setup lint format test smoke synth exp-% clean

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

# Any experiment module can be launched as `make exp-e1_grid`.
exp-%:
	$(BIN)/python -m experiments.$* --config $(CONFIG) --seed $(SEED)

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
