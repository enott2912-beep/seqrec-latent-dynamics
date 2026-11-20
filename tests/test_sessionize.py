from __future__ import annotations

import pytest
from src.data.sessionize import (
    SessionizeError,
    session_lengths,
    sessionize_events,
)

from tests.helpers import build_events


def test_pause_threshold_creates_sessions() -> None:
    frame = build_events(
        [
            ("u1", "i", "v", 0),
            ("u1", "i", "v", 10),
            ("u1", "i", "v", 100),
            ("u1", "i", "v", 110),
            ("u2", "i", "v", 5),
            ("u2", "i", "v", 15),
        ]
    )
    result = sessionize_events(frame, gap_seconds=50)
    assert result["session_id"].tolist() == [
        "u1:s1",
        "u1:s1",
        "u1:s2",
        "u1:s2",
        "u2:s1",
        "u2:s1",
    ]
    assert session_lengths(result).tolist() == [2, 2, 2]


def test_existing_sessions_preserved() -> None:
    frame = build_events([("u1", "i", "v", 0), ("u1", "i", "v", 1000)])
    frame["session_id"] = ["existing-a", "existing-b"]
    result = sessionize_events(frame, gap_seconds=10, overwrite=False)
    assert result["session_id"].tolist() == ["existing-a", "existing-b"]


def test_gap_threshold_is_strict() -> None:
    frame = build_events([("u1", "i", "v", 0), ("u1", "i", "v", 100)])
    result = sessionize_events(frame, gap_seconds=100)
    assert result["session_id"].nunique() == 1


def test_invalid_gap_rejected() -> None:
    frame = build_events([("u1", "i", "v", 0)])
    with pytest.raises(SessionizeError):
        sessionize_events(frame, gap_seconds=-1)


def test_config_is_used_when_gap_is_missing() -> None:
    frame = build_events([("u1", "i", "v", 0), ("u1", "i", "v", 100)])
    result = sessionize_events(frame, config={"sessionization": {"gap_seconds": 10}})
    assert result["session_id"].nunique() == 2
