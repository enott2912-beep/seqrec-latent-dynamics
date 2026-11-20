"""Common utilities: configuration, seeding, logging, run identity, results."""

from src.common.config import (
    ConfigError,
    apply_overrides,
    config_hash,
    deep_merge,
    get_in,
    load_config,
    load_yaml,
    save_config,
)
from src.common.logging import configure_logging, get_logger
from src.common.paths import ensure_project_dirs, project_root, resolve_path
from src.common.results import RunArtifacts, read_run, write_run_result
from src.common.run import git_commit, git_is_dirty, make_run_id
from src.common.seeding import set_seed

__all__ = [
    "ConfigError",
    "RunArtifacts",
    "apply_overrides",
    "config_hash",
    "configure_logging",
    "deep_merge",
    "ensure_project_dirs",
    "get_in",
    "get_logger",
    "git_commit",
    "git_is_dirty",
    "load_config",
    "load_yaml",
    "make_run_id",
    "project_root",
    "read_run",
    "resolve_path",
    "save_config",
    "set_seed",
    "write_run_result",
]
