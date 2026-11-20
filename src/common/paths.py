"""Project-wide path helpers.

Paths in YAML configs are interpreted relative to the project root (the
directory that contains ``pyproject.toml``), not relative to the current
working directory. This keeps commands reproducible from any subdirectory.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

_PROJECT_ROOT_MARKERS = ("pyproject.toml", "PLAN.md")


def project_root(start: Path | str | None = None) -> Path:
    """Return the repository root.

    The search starts at *start* (default: this file) and walks upwards until
    a marker file is found. If no marker exists, the current working directory
    is used as a safe fallback.
    """

    current = Path(start).resolve() if start is not None else Path(__file__).resolve()
    if current.is_file():
        current = current.parent

    for candidate in (current, *current.parents):
        if any((candidate / marker).exists() for marker in _PROJECT_ROOT_MARKERS):
            return candidate
    return Path.cwd().resolve()


def resolve_path(
    value: str | Path | None,
    *,
    root: Path | str | None = None,
) -> Path:
    """Resolve a config path against the project root.

    Absolute paths are returned unchanged. ``None`` is rejected because it
    almost always indicates a missing config value.
    """

    if value is None:
        raise ValueError("Cannot resolve a missing path (None)")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root(root) / path
    return path.resolve()


def ensure_project_dirs(config: Mapping[str, Any] | None = None) -> list[Path]:
    """Create the standard artifact directories and return their paths."""

    if config and isinstance(config.get("paths"), Mapping):
        raw_paths = config["paths"]
    else:
        raw_paths = {
            "data": "data",
            "raw": "data/raw",
            "processed": "data/processed",
            "synthetic": "data/synthetic",
            "results": "results",
            "runs": "results/runs",
            "tables": "results/tables",
            "figures": "results/figures",
            "checkpoints": "results/checkpoints",
        }

    created: list[Path] = []
    for value in raw_paths.values():
        path = resolve_path(value)
        path.mkdir(parents=True, exist_ok=True)
        created.append(path)
    return created
