"""YAML configuration loading, merging and hashing."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, MutableMapping
from pathlib import Path
from typing import Any

import yaml

from src.common.paths import resolve_path

Scalar = str | int | float | bool | None


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or ambiguous."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from *path*."""

    config_path = resolve_path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Expected a mapping at the top level of {config_path}")
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into *base* without mutating either."""

    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _parse_override(item: str) -> tuple[str, Scalar]:
    key, separator, raw_value = item.partition("=")
    if not separator or not key.strip():
        raise ConfigError(f"Override must look like key=value, got: {item!r}")
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"Cannot parse override {item!r}: {exc}") from exc
    return key.strip(), value


def apply_overrides(
    config: Mapping[str, Any],
    overrides: Iterable[str] | Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Apply dotted-key overrides (``train.lr=0.001``) or a mapping."""

    if not overrides:
        return copy.deepcopy(dict(config))

    if isinstance(overrides, Mapping):
        return deep_merge(config, overrides)

    result = copy.deepcopy(dict(config))
    for item in overrides:
        dotted_key, value = _parse_override(item)
        parts = dotted_key.split(".")
        target: MutableMapping[str, Any] = result
        for part in parts[:-1]:
            node = target.get(part)
            if node is None:
                node = {}
                target[part] = node
            if not isinstance(node, MutableMapping):
                raise ConfigError(f"Cannot override {dotted_key!r}: {part!r} is not a mapping")
            target = node
        target[parts[-1]] = value
    return result


def load_config(
    path: str | Path,
    overrides: Iterable[str] | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML config, resolving optional ``extends`` includes.

    ``extends`` may be a path or a list of paths. Includes are merged in order,
    then the current file, then command-line overrides. This is how experiment
    configs inherit from ``configs/base.yaml`` without duplicating the protocol.
    """

    config_path = resolve_path(path)
    config = load_yaml(config_path)
    extends = config.pop("extends", None)
    merged: dict[str, Any] = {}

    if extends is not None:
        parents = [extends] if isinstance(extends, str) else list(extends)
        for parent in parents:
            parent_path = (config_path.parent / str(parent)).resolve()
            merged = deep_merge(merged, load_config(parent_path))

    merged = deep_merge(merged, config)
    return apply_overrides(merged, overrides)


def canonical_json(value: Any) -> str:
    """Stable JSON representation used for hashing and snapshots."""

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def config_hash(config: Mapping[str, Any], length: int | None = None) -> str:
    """Return a deterministic hash of the effective configuration."""

    digest = hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()
    if length is None:
        return digest
    if length <= 0:
        raise ValueError("Hash length must be positive")
    return digest[:length]


def save_config(config: Mapping[str, Any], path: str | Path) -> Path:
    """Write a resolved config (used next to run artifacts)."""

    destination = resolve_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(config), handle, sort_keys=False, allow_unicode=True)
    return destination


def get_in(config: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Read a nested value by dotted key."""

    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def sanitize_name(value: object) -> str:
    """Make a value safe for file and run names."""

    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9._-]+", "-", text)
    return text.strip("-") or "unknown"
