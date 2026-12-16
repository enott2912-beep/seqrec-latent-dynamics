"""Package an E8 synthetic-only job for a private Kaggle GPU notebook."""

from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path
from textwrap import wrap

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = """
import base64
import concurrent.futures
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

root = Path("/kaggle/working/seqrec-e8")
root.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(ARCHIVE)), mode="r:gz") as archive:
    archive.extractall(root, filter="data")

import torch
gpu_count = torch.cuda.device_count()
if not gpu_count:
    raise RuntimeError("E8 requires a Kaggle GPU")
print("Detected GPUs:", [torch.cuda.get_device_name(i) for i in range(gpu_count)], flush=True)

output = Path("/kaggle/working/e8-synthetic")
output.mkdir(exist_ok=True)
variants = ("prediction_switch", "prediction_switch_no_feedback")
jobs = [(preset, model, seed) for preset in ("normal", "hard") for seed in range(142, 147) for model in variants]

def lane(index):
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(index), OMP_NUM_THREADS="1")
    failures = []
    for preset, model, seed in jobs[index::gpu_count]:
        cell = output / preset / model / str(seed)
        cell.mkdir(parents=True, exist_ok=True)
        args = [
            sys.executable, "-u", "-m", "experiments.e8_control",
            "--dataset", preset, "--model", model, "--seed", str(seed),
            "--epochs", "60", "--out", str(cell),
        ]
        print("START", index, preset, model, seed, flush=True)
        with (cell / "worker.log").open("w") as log:
            result = subprocess.run(args, cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT)
        print("EXIT", index, preset, model, seed, result.returncode, flush=True)
        if result.returncode:
            failures.append(str(cell))
    return failures

with concurrent.futures.ThreadPoolExecutor(max_workers=gpu_count) as executor:
    failures = [item for group in executor.map(lane, range(gpu_count)) for item in group]
if failures:
    raise RuntimeError(f"Failed cells: {failures}")
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        for directory in ("src", "experiments", "configs"):
            suffix = ".yaml" if directory == "configs" else ".py"
            for path in sorted((ROOT / directory).rglob(f"*{suffix}")):
                archive.add(path, arcname=path.relative_to(ROOT))
        archive.add(ROOT / "pyproject.toml", arcname="pyproject.toml")
    encoded = base64.b64encode(payload.getvalue()).decode("ascii")
    source = "ARCHIVE = (\n" + "\n".join(f"    {chunk!r}" for chunk in wrap(encoded, 100)) + "\n)\n"
    (args.out / "e8_synthetic.py").write_text(source + SCRIPT, encoding="utf-8")
    (args.out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.owner}/seqrec-e8-synthetic",
        "title": "Seqrec E8 Synthetic",
        "code_file": "e8_synthetic.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "false",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
