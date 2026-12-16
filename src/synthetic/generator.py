"""Controlled synthetic event generator with known latent states.

The generator follows expressions (4) and (5) of the technical specification::

    P(s_{t+1} = l | s_t = k) = A[k, l]          (4)
    P(i_t = i | s_t = k) = B[k, i]              (5)

Additional controls required by the specification:

* ``Ks`` discrete states (3..8) and a catalog with power-law popularity;
* a transition matrix ``A`` with configurable state persistence, which makes
  state durations geometric with mean ``1 / (1 - p_stay[k])``;
* state-item distributions ``B`` whose pairwise distance is controlled by
  ``distinguishability``;
* a noise level ``epsilon``: that fraction of events is sampled independently
  of the current state and flagged in the ground truth;
* state-dependent inter-event intervals ``delta_tau`` and action types, so the
  temporal and action channels are informative; the interval that follows an
  event is drawn from the distribution of that event's state (``tau_means``);
* ground truth for every event: ``seq_id``, ``position``, ``state_id``,
  ``is_change_point`` and ``is_noise``.

Sampling uses explicit cumulative distributions and a single
``numpy.random.Generator``; the same config and seed produce byte-identical
artifacts. The generator does not depend on pandas RNG state.

CLI::

    python -m src.synthetic.generator \
        --config configs/synthetic/easy.yaml --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import config_hash, get_in, load_config, sanitize_name
from src.common.logging import configure_logging, get_logger
from src.common.paths import resolve_path
from src.common.seeding import set_seed
from src.data.schema import validate_events

LOGGER = get_logger("synthetic")
GENERATOR_VERSION = 1


class SyntheticError(ValueError):
    """Raised when a synthetic-generation config is invalid."""


@dataclass(frozen=True)
class SyntheticConfig:
    """Validated parameters of one synthetic dataset."""

    preset: str
    n_sequences: int
    seq_len_min: int
    seq_len_max: int
    catalog_size: int
    n_states: int
    popularity_alpha: float
    distinguishability: float
    noise: float
    stay_probs: tuple[float, ...]
    action_types: tuple[str, ...]
    action_separation: float
    tau_means: tuple[float, ...]
    noise_tau_mean: float
    initial_state_probs: tuple[float, ...]
    start_timestamp: int
    start_spread_seconds: int
    output_dir: str | None
    seed: int | None
    balanced_popularity: bool = False

    @property
    def mean_state_durations(self) -> tuple[float, ...]:
        return tuple(1.0 / (1.0 - value) for value in self.stay_probs)

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> SyntheticConfig:
        section = _synthetic_section(config)
        n_states = _as_int(section, "n_states", 4)
        if not 3 <= n_states <= 8:
            raise SyntheticError("n_states (Ks) must be in [3, 8] per the specification")

        seq_len_min = _as_int(section, "seq_len_min", 50)
        seq_len_max = _as_int(section, "seq_len_max", 200)
        if seq_len_min < 1 or seq_len_max < seq_len_min:
            raise SyntheticError("Require 1 <= seq_len_min <= seq_len_max")

        catalog_size = _as_int(section, "catalog_size", 1000)
        if catalog_size < n_states:
            raise SyntheticError("catalog_size must be at least n_states")

        n_sequences = _as_int(section, "n_sequences", 10_000)
        if n_sequences < 1:
            raise SyntheticError("n_sequences must be positive")

        alpha = _as_float(section, "popularity_alpha", 1.2)
        if alpha < 0.0:
            raise SyntheticError("popularity_alpha must be non-negative")

        distinguishability = _as_float(section, "distinguishability", 0.8)
        noise = _as_float(section, "noise", 0.05)
        _check_probability(distinguishability, "distinguishability")
        _check_probability(noise, "noise")

        stay_probs = _stay_probs(section.get("p_stay", 0.9), n_states)

        action_types = tuple(str(value) for value in section.get("action_types", ("view",)))
        if not action_types or len(set(action_types)) != len(action_types):
            raise SyntheticError("action_types must be a non-empty list of unique strings")
        action_separation = _as_float(section, "action_separation", 0.7)
        _check_probability(action_separation, "action_separation")

        tau_means = _tau_means(section, n_states)
        noise_tau_mean = _as_float(section, "noise_tau_mean", float(np.mean(tau_means)))
        if noise_tau_mean <= 0.0:
            raise SyntheticError("noise_tau_mean must be positive")

        initial_state_probs = _initial_probs(section.get("initial_state_probs"), n_states)
        balanced_popularity = section.get("balanced_popularity", False)
        if not isinstance(balanced_popularity, bool):
            raise SyntheticError("balanced_popularity must be a boolean")
        if balanced_popularity and (
            len(set(stay_probs)) != 1 or len(set(initial_state_probs)) != 1
        ):
            raise SyntheticError("balanced_popularity requires symmetric transitions and uniform initial states")

        start_timestamp = _as_int(section, "start_timestamp", 1_700_000_000)
        start_spread = _as_int(section, "start_spread_seconds", 30 * 24 * 3600)
        if start_timestamp < 0 or start_spread < 0:
            raise SyntheticError("start_timestamp and start_spread_seconds must be non-negative")

        output_dir = section.get("output_dir")
        seed_value = section.get("seed")
        seed = None if seed_value is None else int(seed_value)

        return cls(
            preset=str(section.get("preset", "custom")),
            n_sequences=n_sequences,
            seq_len_min=seq_len_min,
            seq_len_max=seq_len_max,
            catalog_size=catalog_size,
            n_states=n_states,
            popularity_alpha=alpha,
            distinguishability=distinguishability,
            noise=noise,
            stay_probs=stay_probs,
            action_types=action_types,
            action_separation=action_separation,
            tau_means=tau_means,
            noise_tau_mean=noise_tau_mean,
            initial_state_probs=initial_state_probs,
            start_timestamp=start_timestamp,
            start_spread_seconds=start_spread,
            output_dir=None if output_dir is None else str(output_dir),
            seed=seed,
            balanced_popularity=balanced_popularity,
        )


@dataclass(frozen=True)
class SyntheticData:
    """Generated events, ground truth and the parameters that produced them."""

    events: pd.DataFrame
    ground_truth: pd.DataFrame
    params: dict[str, Any]

    @property
    def n_events(self) -> int:
        return len(self.events)

    @property
    def n_sequences(self) -> int:
        return int(self.events["user_id"].nunique())


@dataclass(frozen=True)
class SyntheticArtifacts:
    events_path: Path
    ground_truth_path: Path
    params_path: Path
    run_id: str


def _synthetic_section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    section = config.get("synthetic")
    if isinstance(section, Mapping):
        return section
    if "n_sequences" in config and "catalog_size" in config:
        return config
    raise SyntheticError("Config has no 'synthetic' mapping")


def _as_int(section: Mapping[str, Any], key: str, default: int) -> int:
    value = section.get(key, default)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SyntheticError(f"{key} must be an integer, got {value!r}") from exc


def _as_float(section: Mapping[str, Any], key: str, default: float) -> float:
    value = section.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise SyntheticError(f"{key} must be a number, got {value!r}") from exc


def _check_probability(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise SyntheticError(f"{name} must be in [0, 1], got {value}")


def _stay_probs(value: Any, n_states: int) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        values = tuple(float(item) for item in value)
        if len(values) != n_states:
            raise SyntheticError("p_stay list length must equal n_states")
    else:
        values = (float(value),) * n_states
    for item in values:
        if not 0.0 <= item < 1.0:
            raise SyntheticError("Each p_stay must be in [0, 1)")
    return values


def _tau_means(section: Mapping[str, Any], n_states: int) -> tuple[float, ...]:
    explicit = section.get("tau_means")
    if explicit is None:
        base = _as_float(section, "tau_mean_base", 1800.0)
        separation = _as_float(section, "tau_separation", 1.0)
        if base <= 0.0:
            raise SyntheticError("tau_mean_base must be positive")
        grid = np.linspace(-1.0, 1.0, n_states)
        values = np.exp(separation * grid) * base
    else:
        values = np.asarray(tuple(float(item) for item in explicit), dtype=float)
    if values.shape != (n_states,):
        raise SyntheticError("tau_means length must equal n_states")
    if not np.isfinite(values).all() or (values <= 0.0).any():
        raise SyntheticError("tau_means must be finite and positive")
    return tuple(float(item) for item in values)


def _initial_probs(value: Any, n_states: int) -> tuple[float, ...]:
    if value is None:
        return (1.0 / n_states,) * n_states
    values = np.asarray(tuple(float(item) for item in value), dtype=float)
    if values.shape != (n_states,):
        raise SyntheticError("initial_state_probs length must equal n_states")
    if (values < 0.0).any() or values.sum() <= 0.0:
        raise SyntheticError("initial_state_probs must be non-negative with a positive sum")
    return tuple(float(item) for item in values / values.sum())


def _power_law_popularity(
    rng: np.random.Generator, catalog_size: int, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return popularity over item indices and a rank permutation."""

    order = rng.permutation(catalog_size)
    ranks = np.empty(catalog_size, dtype=np.int64)
    ranks[order] = np.arange(catalog_size)
    weights = np.power(ranks + 1.0, -alpha)
    popularity = weights / weights.sum()
    return popularity, order


def _state_item_distributions(
    catalog_size: int,
    n_states: int,
    popularity: np.ndarray,
    order: np.ndarray,
    *,
    distinguishability: float,
    alpha: float,
    balanced_popularity: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``B`` as a mixture of the global and state-specific popularity.

    Each state owns a disjoint signature block of the catalog. With
    ``distinguishability = 1`` a state only emits its signature items; with
    ``0`` every row equals the global popularity. The parameter therefore
    directly controls the total-variation distance between rows of ``B``.
    """

    blocks = np.array_split(order, n_states)
    specific = np.zeros((n_states, catalog_size), dtype=float)
    for state, block in enumerate(blocks):
        local = np.power(np.arange(block.size) + 1.0, -alpha)
        specific[state, block] = local / local.sum()

    if balanced_popularity:
        # Partition cumulative probability into equal-mass intervals. A
        # boundary item can belong to two (or more) states.
        upper = np.cumsum(popularity[order])
        lower = np.concatenate(([0.0], upper[:-1]))
        for state in range(n_states):
            overlap = np.minimum(upper, (state + 1) / n_states) - np.maximum(lower, state / n_states)
            specific[state, order] = n_states * np.maximum(overlap, 0.0)

    matrix = (1.0 - distinguishability) * popularity[None, :] + distinguishability * specific
    matrix /= matrix.sum(axis=1, keepdims=True)
    return matrix, specific


def _transition_matrix(stay_probs: Sequence[float]) -> np.ndarray:
    n_states = len(stay_probs)
    matrix = np.zeros((n_states, n_states), dtype=float)
    for state, stay in enumerate(stay_probs):
        off_diagonal = (1.0 - stay) / (n_states - 1)
        matrix[state, :] = off_diagonal
        matrix[state, state] = stay
    return matrix


def _action_matrix(n_states: int, action_types: Sequence[str], separation: float) -> np.ndarray:
    n_actions = len(action_types)
    uniform = 1.0 / n_actions
    matrix = np.full((n_states, n_actions), (1.0 - separation) * uniform)
    preferred = np.arange(n_states) % n_actions
    matrix[np.arange(n_states), preferred] += separation
    return matrix


def _pairwise_tv(matrix: np.ndarray) -> tuple[float, float]:
    n_rows = matrix.shape[0]
    if n_rows < 2:
        return 0.0, 0.0
    distances = 0.5 * np.abs(matrix[:, None, :] - matrix[None, :, :]).sum(axis=-1)
    upper = distances[np.triu_indices(n_rows, k=1)]
    return float(upper.mean()), float(upper.min())


def _sample_index(rng: np.random.Generator, cdf: np.ndarray) -> int:
    value = int(np.searchsorted(cdf, rng.random(), side="right"))
    return min(value, len(cdf) - 1)


def _rounded(matrix: np.ndarray, decimals: int = 12) -> list[Any]:
    return np.round(np.asarray(matrix, dtype=float), decimals).tolist()


def generate_synthetic(
    config: SyntheticConfig | Mapping[str, Any],
    *,
    seed: int | None = None,
) -> SyntheticData:
    """Generate sequences, ground truth and the true parameters."""

    spec = config if isinstance(config, SyntheticConfig) else SyntheticConfig.from_mapping(config)
    effective_seed = seed if seed is not None else spec.seed
    if effective_seed is None:
        raise SyntheticError("A seed is required (pass seed= or set synthetic.seed)")
    effective_seed = int(effective_seed)
    if effective_seed < 0:
        raise SyntheticError("seed must be non-negative")

    rng = np.random.default_rng(effective_seed)
    popularity, order = _power_law_popularity(rng, spec.catalog_size, spec.popularity_alpha)
    item_matrix, _ = _state_item_distributions(
        spec.catalog_size,
        spec.n_states,
        popularity,
        order,
        distinguishability=spec.distinguishability,
        alpha=spec.popularity_alpha,
        balanced_popularity=spec.balanced_popularity,
    )
    transition = _transition_matrix(spec.stay_probs)
    actions = _action_matrix(spec.n_states, spec.action_types, spec.action_separation)
    initial = np.asarray(spec.initial_state_probs, dtype=float)
    initial /= initial.sum()

    cdf_items = np.cumsum(item_matrix, axis=1)
    cdf_transition = np.cumsum(transition, axis=1)
    cdf_actions = np.cumsum(actions, axis=1)
    cdf_popularity = np.cumsum(popularity)
    cdf_noise_actions = np.cumsum(np.full(len(spec.action_types), 1.0 / len(spec.action_types)))

    lengths = rng.integers(spec.seq_len_min, spec.seq_len_max + 1, size=spec.n_sequences)
    total = int(lengths.sum())
    width = max(1, len(str(spec.catalog_size - 1)))
    catalog = np.array(
        [f"item{index:0{width}d}" for index in range(spec.catalog_size)],
        dtype=object,
    )
    action_names = np.array(spec.action_types, dtype=object)
    sequence_ids = np.array([f"seq{index:06d}" for index in range(spec.n_sequences)], dtype=object)

    user_ids = np.repeat(sequence_ids, lengths)
    positions = np.concatenate([np.arange(length, dtype=np.int64) for length in lengths])
    item_indices = np.empty(total, dtype=np.int64)
    action_indices = np.empty(total, dtype=np.int64)
    timestamps = np.empty(total, dtype=np.int64)
    states = np.empty(total, dtype=np.int64)
    change_points = np.zeros(total, dtype=bool)
    noise_flags = np.zeros(total, dtype=bool)

    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
    tau_means = np.asarray(spec.tau_means, dtype=float)

    for sequence, length in enumerate(lengths.tolist()):
        offset = int(offsets[sequence])
        state = int(rng.choice(spec.n_states, p=initial))
        timestamp = spec.start_timestamp + int(rng.integers(0, spec.start_spread_seconds + 1))
        for position in range(length):
            if position > 0:
                previous = state
                state = _sample_index(rng, cdf_transition[previous])
                change_points[offset + position] = state != previous

            is_noise = bool(rng.random() < spec.noise)
            if is_noise:
                item = _sample_index(rng, cdf_popularity)
                action = _sample_index(rng, cdf_noise_actions)
                delta = max(1, round(rng.exponential(spec.noise_tau_mean)))
            else:
                item = _sample_index(rng, cdf_items[state])
                action = _sample_index(rng, cdf_actions[state])
                delta = max(1, round(rng.exponential(tau_means[state])))

            index = offset + position
            item_indices[index] = item
            action_indices[index] = action
            timestamps[index] = timestamp
            states[index] = state
            noise_flags[index] = is_noise
            timestamp += delta

    item_ids = catalog[item_indices]
    action_values = action_names[action_indices]

    events = validate_events(
        pd.DataFrame(
            {
                "user_id": user_ids,
                "item_id": item_ids,
                "action_type": action_values,
                "timestamp": timestamps,
            }
        )
    )
    ground_truth = pd.DataFrame(
        {
            "seq_id": user_ids,
            "position": positions,
            "item_id": item_ids,
            "action_type": action_values,
            "timestamp": timestamps,
            "state_id": states,
            "is_change_point": change_points,
            "is_noise": noise_flags,
        }
    )

    mean_tv, min_tv = _pairwise_tv(item_matrix)
    params: dict[str, Any] = {
        "generator": {
            "name": "seqrec-latent-dynamics.synthetic",
            "version": GENERATOR_VERSION,
            "preset": spec.preset,
            "seed": effective_seed,
        },
        "size": {
            "n_sequences": spec.n_sequences,
            "n_events": total,
            "seq_len_min": spec.seq_len_min,
            "seq_len_max": spec.seq_len_max,
            "catalog_size": spec.catalog_size,
            "n_states": spec.n_states,
            "item_id_width": width,
        },
        "process": {
            "popularity_alpha": spec.popularity_alpha,
            "noise_epsilon": spec.noise,
            "distinguishability": spec.distinguishability,
            **({"balanced_popularity": True} if spec.balanced_popularity else {}),
            "b_mean_pairwise_tv": mean_tv,
            "b_min_pairwise_tv": min_tv,
            "A": _rounded(transition),
            "B": _rounded(item_matrix),
            "action_probs": _rounded(actions),
            "popularity": _rounded(popularity),
            "tau_means": list(spec.tau_means),
            "noise_tau_mean": spec.noise_tau_mean,
            "initial_state_probs": list(spec.initial_state_probs),
            "state_duration_means": list(spec.mean_state_durations),
            "action_types": list(spec.action_types),
        },
        "counts": {
            "n_noise_events": int(noise_flags.sum()),
            "n_change_points": int(change_points.sum()),
        },
        "config_hash": config_hash({"synthetic": _dataclass_dict(spec), "seed": effective_seed}),
    }

    LOGGER.info(
        "Generated %d sequences / %d events (Ks=%d, N=%d, noise=%.3f, B tv=%.3f)",
        spec.n_sequences,
        total,
        spec.n_states,
        spec.catalog_size,
        spec.noise,
        mean_tv,
    )
    return SyntheticData(events=events, ground_truth=ground_truth, params=params)


def _dataclass_dict(spec: SyntheticConfig) -> dict[str, Any]:
    return {
        "preset": spec.preset,
        "n_sequences": spec.n_sequences,
        "seq_len_min": spec.seq_len_min,
        "seq_len_max": spec.seq_len_max,
        "catalog_size": spec.catalog_size,
        "n_states": spec.n_states,
        "popularity_alpha": spec.popularity_alpha,
        "distinguishability": spec.distinguishability,
        **({"balanced_popularity": True} if spec.balanced_popularity else {}),
        "noise": spec.noise,
        "stay_probs": list(spec.stay_probs),
        "action_types": list(spec.action_types),
        "action_separation": spec.action_separation,
        "tau_means": list(spec.tau_means),
        "noise_tau_mean": spec.noise_tau_mean,
        "initial_state_probs": list(spec.initial_state_probs),
        "start_timestamp": spec.start_timestamp,
        "start_spread_seconds": spec.start_spread_seconds,
    }


def write_synthetic_dataset(
    data: SyntheticData,
    output_dir: str | Path,
    *,
    seed: int,
    preset: str | None = None,
) -> SyntheticArtifacts:
    """Write events/ground-truth CSV and the parameter JSON deterministically."""

    directory = resolve_path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    name = sanitize_name(preset or data.params["generator"]["preset"])
    prefix = f"{name}__s{int(seed)}"

    events_path = directory / f"{prefix}__events.csv"
    ground_truth_path = directory / f"{prefix}__ground_truth.csv"
    params_path = directory / f"{prefix}__params.json"

    data.events.to_csv(events_path, index=False, lineterminator="\n")
    data.ground_truth.to_csv(ground_truth_path, index=False, lineterminator="\n")
    with params_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data.params, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    LOGGER.info(
        "Wrote synthetic dataset to %s (%d events, %d rows of ground truth)",
        directory,
        len(data.events),
        len(data.ground_truth),
    )
    return SyntheticArtifacts(
        events_path=events_path,
        ground_truth_path=ground_truth_path,
        params_path=params_path,
        run_id=prefix,
    )


def generate_to_disk(
    config: SyntheticConfig | Mapping[str, Any],
    *,
    seed: int | None = None,
    output_dir: str | Path | None = None,
) -> tuple[SyntheticData, SyntheticArtifacts]:
    """Load a config, generate one dataset and persist it."""

    spec = config if isinstance(config, SyntheticConfig) else SyntheticConfig.from_mapping(config)
    effective_seed = seed if seed is not None else spec.seed
    if effective_seed is None:
        if isinstance(config, Mapping):
            effective_seed = int(get_in(config, "project.seed", 42))
        else:
            effective_seed = 42
    effective_seed = int(effective_seed)
    data = generate_synthetic(spec, seed=effective_seed)
    destination = output_dir or spec.output_dir or f"data/synthetic/{sanitize_name(spec.preset)}"
    artifacts = write_synthetic_dataset(data, destination, seed=effective_seed, preset=spec.preset)
    return data, artifacts


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/synthetic/easy.yaml",
        help="YAML config (usually a preset that extends configs/base.yaml)",
    )
    parser.add_argument("--seed", type=int, default=None, help="override synthetic.seed")
    parser.add_argument(
        "--out",
        default=None,
        help="override the output directory (default: synthetic.output_dir)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    configure_logging(get_in(config, "logging.level", "INFO"))

    spec = SyntheticConfig.from_mapping(config)
    effective_seed = args.seed if args.seed is not None else spec.seed
    if effective_seed is None:
        effective_seed = int(get_in(config, "project.seed", 42))
    set_seed(int(effective_seed))

    output = args.out or spec.output_dir or f"data/synthetic/{sanitize_name(spec.preset)}"
    data, artifacts = generate_to_disk(spec, seed=int(effective_seed), output_dir=output)
    print(f"run_id:       {artifacts.run_id}")
    print(f"events:       {artifacts.events_path}")
    print(f"ground_truth: {artifacts.ground_truth_path}")
    print(f"params:       {artifacts.params_path}")
    print(
        f"generated:    {data.n_sequences} sequences, {data.n_events} events, "
        f"noise={data.params['process']['noise_epsilon']:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
