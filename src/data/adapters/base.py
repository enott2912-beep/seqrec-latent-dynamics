"""Adapter interface for real datasets.

Adapters are implemented in stage 8. Their only job is to read a dataset in
its native format and return **canonical events** (see
:mod:`src.data.schema`): ``user_id``, ``item_id``, ``action_type``,
``timestamp`` (Unix UTC seconds) and optional ``is_organic``/``session_id``.
Split boundaries and vocabulary stay in YAML configs, never in adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

import pandas as pd

from src.common.logging import get_logger
from src.data.schema import validate_events

LOGGER = get_logger("data.adapters")


class AdapterError(ValueError):
    """Raised when a dataset cannot be converted to canonical events."""


class BaseAdapter(ABC):
    """Base class for dataset adapters.

    Subclasses implement :meth:`load_raw` and return a canonical DataFrame.
    :meth:`load` performs validation, so every adapter produces the same
    contract regardless of the source format.
    """

    name: ClassVar[str] = "base"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    @abstractmethod
    def load_raw(self) -> pd.DataFrame:
        """Read the source and return canonical event columns."""

    def load(self) -> pd.DataFrame:
        """Load, validate and log the canonical event table."""

        frame = validate_events(self.load_raw())
        LOGGER.info(
            "Adapter %s loaded %d events from %d users (%d items)",
            self.name,
            len(frame),
            frame["user_id"].nunique(),
            frame["item_id"].nunique(),
        )
        return frame

    def __call__(self) -> pd.DataFrame:
        return self.load()
