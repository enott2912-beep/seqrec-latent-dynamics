"""Deterministic random seeding for Python, NumPy and (optionally) PyTorch."""

from __future__ import annotations

import os
import random
from contextlib import suppress

import numpy as np


def set_seed(
    seed: int,
    *,
    deterministic_torch: bool = True,
    check_hash_seed: bool = True,
) -> int:
    """Seed every RNG used by the project and return the seed.

    ``PYTHONHASHSEED`` must be set before the interpreter starts; this
    function sets it for child processes. With ``check_hash_seed=True`` a
    conflicting pre-existing value raises; training loops pass ``False`` so
    multiple seeds can run in one process.
    """

    if seed < 0:
        raise ValueError("seed must be non-negative")

    existing = os.environ.get("PYTHONHASHSEED")
    if check_hash_seed and existing is not None and existing not in {str(seed), "random"}:
        raise RuntimeError(
            "PYTHONHASHSEED is already set to a different value "
            f"({existing!r}); restart the process with PYTHONHASHSEED={seed}"
        )
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    try:  # PyTorch is an optional dependency at stage 1.
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        with suppress(AttributeError, TypeError):  # pragma: no cover - older torch
            torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def seed_worker(worker_id: int) -> None:  # pragma: no cover - exercised in stage 5
    """Seed a DataLoader worker from the global NumPy RNG."""

    del worker_id
    worker_seed = np.random.randint(0, 2**32 - 1)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
