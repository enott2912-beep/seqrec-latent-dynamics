"""Run identity: git commit, run names and environment fingerprints."""

from __future__ import annotations

import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import sanitize_name
from src.common.paths import project_root

_UNKNOWN = "unknown"


def _git(args: list[str], *, cwd: Path | None = None) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(cwd or project_root()),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return _UNKNOWN
    return completed.stdout.strip() or _UNKNOWN


def git_commit(*, cwd: Path | str | None = None) -> str:
    """Return the current commit hash, or ``"unknown"`` outside a repo."""

    return _git(["rev-parse", "HEAD"], cwd=Path(cwd) if cwd else None)


def git_is_dirty(*, cwd: Path | str | None = None) -> bool | None:
    """Return whether the working tree has uncommitted changes."""

    status = _git(["status", "--porcelain"], cwd=Path(cwd) if cwd else None)
    if status == _UNKNOWN:
        return None
    return bool(status)


def make_run_id(
    dataset: str,
    model: str,
    preset: str,
    seed: int,
    cfg_hash: str,
    *,
    hash_length: int = 8,
) -> str:
    """Build ``{dataset}__{model}__{preset}__s{seed}__{hash8}``."""

    if seed < 0:
        raise ValueError("seed must be non-negative")
    if hash_length <= 0:
        raise ValueError("hash_length must be positive")
    digest = re.sub(r"[^0-9a-f]", "", cfg_hash.lower())[:hash_length] or "nohash"
    return "__".join(
        (
            sanitize_name(dataset),
            sanitize_name(model),
            sanitize_name(preset),
            f"s{seed}",
            digest,
        )
    )


@dataclass(frozen=True)
class EnvironmentInfo:
    """Versions captured with each run for reproducibility."""

    python: str
    platform: str
    numpy: str
    pandas: str

    def as_dict(self) -> dict[str, str]:
        return {
            "python": self.python,
            "platform": self.platform,
            "numpy": self.numpy,
            "pandas": self.pandas,
        }


def environment_info() -> EnvironmentInfo:
    return EnvironmentInfo(
        python=sys.version.split()[0],
        platform=platform.platform(),
        numpy=np.__version__,
        pandas=pd.__version__,
    )


def package_versions(*packages: str) -> dict[str, Any]:  # pragma: no cover - stage 5+
    """Best-effort importlib.metadata helper for optional dependencies."""

    from importlib import metadata

    versions: dict[str, Any] = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions
