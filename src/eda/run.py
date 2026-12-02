from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import psutil

from src.data.loaders.common import RESULTS, ROOT, write_json

if __name__ == "__main__":
    notebook = Path(sys.argv[1]).resolve()
    dataset = sys.argv[2]
    output = RESULTS / dataset
    output.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", os.defpath)
    )
    started = time.monotonic()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--ExecutePreprocessor.timeout=840",
            "--output-dir",
            str(output),
            str(notebook),
        ],
        cwd=ROOT,
        env=environment,
        timeout=900,
        check=True,
    )
    write_json(
        output / "run.json",
        {
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "architecture": platform.machine(),
            "ram_bytes": psutil.virtual_memory().total,
            "python": platform.python_version(),
            "executed_notebook": notebook.name,
        },
    )
