from __future__ import annotations

import pandas as pd
import pytest
from src.data.adapters.base import BaseAdapter
from src.data.schema import SchemaError


class GoodAdapter(BaseAdapter):
    name = "good"

    def load_raw(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "user_id": ["u1", "u1"],
                "item_id": ["i1", "i2"],
                "action_type": ["view", "click"],
                "timestamp": [1, 2],
            }
        )


class BadAdapter(BaseAdapter):
    name = "bad"

    def load_raw(self) -> pd.DataFrame:
        return pd.DataFrame({"user_id": ["u1"]})


def test_adapter_load_returns_canonical_events() -> None:
    frame = GoodAdapter().load()
    assert list(frame.columns[:4]) == ["user_id", "item_id", "action_type", "timestamp"]
    assert frame["timestamp"].dtype == "int64"


def test_adapter_validation_failure() -> None:
    with pytest.raises(SchemaError):
        BadAdapter().load()


def test_base_adapter_is_abstract() -> None:
    with pytest.raises(TypeError):
        BaseAdapter()  # type: ignore[abstract]
