"""Run the E1 benchmark on Modal, using one worker per scenario and seed."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from itertools import product
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path("/app")
MOUNT = Path("/benchmark")
VOLUME_NAME = "seqrec-e1"
PILOT_TIMEOUT = 30 * 60

base = modal.Image.debian_slim(python_version="3.11").pip_install(
    "numpy==2.2.6",
    "pandas==2.2.3",
    "scipy==1.15.3",
    "PyYAML==6.0.2",
    "psutil==6.1.1",
    "typing-extensions>=4.10",
)


def _with_source(image: modal.Image) -> modal.Image:
    image = image.env(
        {
            "PYTHONPATH": str(REMOTE_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    ).workdir(str(REMOTE_ROOT))
    for directory in ("src", "configs", "experiments"):
        image = image.add_local_dir(ROOT / directory, str(REMOTE_ROOT / directory))
    return image.add_local_file(ROOT / "pyproject.toml", str(REMOTE_ROOT / "pyproject.toml"))


gpu_image = _with_source(
    base.pip_install("torch==2.6.0+cu124", index_url="https://download.pytorch.org/whl/cu124")
)
app = modal.App("seqrec-e1")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _run(
    config: str,
    scenario: str,
    seed: int,
    campaign: str,
    part: str,
    source: str,
    *,
    process_timeout: int | None = None,
) -> str:
    from experiments.e1_synthetic import CLASSIC_MODELS, NEURAL_MODELS

    root = MOUNT / campaign
    shard = Path(scenario) / f"s{seed}" / part
    models = list(CLASSIC_MODELS) if part == "classic" else list(NEURAL_MODELS)
    argv = [
        sys.executable,
        "-m",
        "experiments.e1_synthetic",
        "--config",
        config,
        "--scenario",
        scenario,
        "--seeds",
        str(seed),
        "--models",
        *models,
        "--data-dir",
        str(root / "data" / part),
        "--runs-dir",
        str(root / "runs" / shard),
        "--tables-dir",
        str(root / "tables" / shard),
        "--checkpoint-dir",
        str(root / "checkpoints" / shard),
        "--resume",
    ]
    try:
        subprocess.run(
            argv, check=True, env={**os.environ, "SEQREC_SOURCE": source}, timeout=process_timeout
        )
    finally:
        volume.commit()
    return str(shard)


@app.function(
    image=_with_source(base),
    volumes={str(MOUNT): volume},
    cpu=2,
    memory=8192,
    max_containers=4,
    timeout=4 * 3600,
)
def run_classic(config: str, scenario: str, seed: int, campaign: str, source: str) -> str:
    return _run(config, scenario, seed, campaign, "classic", source)


@app.function(
    image=gpu_image,
    volumes={str(MOUNT): volume},
    gpu="L4",
    cpu=4,
    memory=12288,
    max_containers=2,
    timeout=4 * 3600,
)
def run_neural(config: str, scenario: str, seed: int, campaign: str, source: str) -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The Modal worker must expose a CUDA GPU")
    return _run(config, scenario, seed, campaign, "neural", source)


@app.function(
    image=gpu_image,
    volumes={str(MOUNT): volume},
    gpu="T4",
    cpu=(2, 2),
    memory=(6144, 6144),
    max_containers=1,
    retries=0,
    startup_timeout=120,
    timeout=PILOT_TIMEOUT,
    scaledown_window=5,
)
def run_t4_pilot(config: str, scenario: str, seed: int, campaign: str, source: str) -> str:
    return _run(
        config, scenario, seed, campaign, "neural", source, process_timeout=PILOT_TIMEOUT - 60
    )


@app.local_entrypoint()
def main(matrix: str = "t4-pilot", part: str = "neural", all_jobs: bool = False) -> None:
    from src.common.config import load_config
    from src.common.run import git_commit, git_is_dirty

    from experiments.e1_data import scenarios

    configurations = {
        "t4-pilot": "configs/experiments/e1_t4_pilot.yaml",
        "anchors": "configs/experiments/e1_synthetic.yaml",
        "grid": "configs/experiments/e1_grid.yaml",
        "val75": "configs/experiments/e1_val75.yaml",
    }
    if matrix not in configurations:
        raise ValueError(f"Choose a matrix from {list(configurations)}")
    if part not in {"classic", "neural", "all"}:
        raise ValueError("Choose classic, neural or all for --part")
    if matrix == "t4-pilot" and (part != "neural" or all_jobs):
        raise ValueError("The T4 pilot runs one neural shard")
    config_path = configurations[matrix]
    config = load_config(config_path)
    source = git_commit(cwd=ROOT)
    if not re.fullmatch(r"[0-9a-f]{40}", source):
        raise ValueError("Could not identify the source commit")
    if git_is_dirty(cwd=ROOT):
        source += "+working-tree"
    names = [scenario.name for scenario in scenarios(config)]
    seeds = config["experiment"]["seeds"]
    jobs = [(config_path, name, seed, matrix, source) for name, seed in product(names, seeds)]
    if matrix == "t4-pilot":
        shard = run_t4_pilot.remote(*jobs[0])
        print(f"Completed {matrix}/{shard} on volume {VOLUME_NAME}")
        return
    if not all_jobs:
        jobs = jobs[:1]
    workers = {"classic": run_classic, "neural": run_neural}
    for kind in workers if part == "all" else (part,):
        for shard in workers[kind].starmap(jobs):
            print(f"Completed {matrix}/{shard} on volume {VOLUME_NAME}")
