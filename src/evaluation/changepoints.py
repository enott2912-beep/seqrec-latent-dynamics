"""Changepoint precision/recall/F1 with a tolerance window.

Inputs may be boolean event-level arrays or integer position arrays. A true
changepoint is detected if an unmatched predicted changepoint lies inside
``[t - window, t + window]``; the nearest prediction is used. This is the
protocol fixed in ``PLAN.md`` (window ``±3`` by default).

The delay is the signed distance ``prediction - truth`` for matched pairs
(positive means detection after the change). False alarms are also reported
per 100 events.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


class ChangepointError(ValueError):
    """Raised for malformed changepoint inputs."""


@dataclass(frozen=True)
class ChangepointMetrics:
    precision: float
    recall: float
    f1: float
    n_true: int
    n_predicted: int
    n_detected: int
    n_false_alarms: int
    mean_delay: float | None
    mean_absolute_delay: float | None
    false_alarms_per_100: float
    n_events: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "n_true": self.n_true,
            "n_predicted": self.n_predicted,
            "n_detected": self.n_detected,
            "n_false_alarms": self.n_false_alarms,
            "mean_delay": self.mean_delay,
            "mean_absolute_delay": self.mean_absolute_delay,
            "false_alarms_per_100": self.false_alarms_per_100,
            "n_events": self.n_events,
        }


def _to_indices(
    values: Sequence[bool] | Sequence[int] | np.ndarray,
    *,
    name: str,
    n_events: int | None,
) -> tuple[set[int], int | None]:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ChangepointError(f"{name} must be one-dimensional")
    if array.dtype == bool:
        if n_events is not None and n_events != array.size:
            raise ChangepointError("n_events does not match the boolean array length")
        return set(int(index) for index in np.flatnonzero(array)), int(array.size)
    indices = {int(value) for value in array.ravel().tolist()}
    if any(value < 0 for value in indices):
        raise ChangepointError(f"{name} contains negative positions")
    if n_events is not None and indices and max(indices) >= n_events:
        raise ChangepointError(f"{name} contains positions outside [0, n_events)")
    return indices, n_events


def evaluate_changepoints(
    true_changes: Sequence[bool] | Sequence[int] | np.ndarray,
    predicted_changes: Sequence[bool] | Sequence[int] | np.ndarray,
    *,
    window: int = 3,
    n_events: int | None = None,
) -> ChangepointMetrics:
    """Compute window-matched changepoint metrics."""

    if int(window) < 0:
        raise ChangepointError("window must be non-negative")
    window = int(window)
    true_indices, true_length = _to_indices(true_changes, name="true_changes", n_events=n_events)
    predicted_indices, predicted_length = _to_indices(
        predicted_changes, name="predicted_changes", n_events=n_events
    )
    if true_length is not None and predicted_length is not None and true_length != predicted_length:
        raise ChangepointError("Boolean arrays must have the same length")
    total_events = n_events or true_length or predicted_length
    if total_events is None or total_events <= 0:
        raise ChangepointError("n_events must be positive")

    available = sorted(predicted_indices)
    matched: set[int] = set()
    delays: list[int] = []
    n_detected = 0
    for truth in sorted(true_indices):
        candidates = [
            position
            for position in available
            if position not in matched and abs(position - truth) <= window
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda position: (abs(position - truth), position))
        matched.add(best)
        delays.append(best - truth)
        n_detected += 1

    n_true = len(true_indices)
    n_predicted = len(predicted_indices)
    n_false_alarms = n_predicted - n_detected
    if n_true == 0 and n_predicted == 0:
        precision = recall = f1 = 1.0
    else:
        precision = n_detected / n_predicted if n_predicted else 0.0
        recall = n_detected / n_true if n_true else 0.0
        f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)

    return ChangepointMetrics(
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        n_true=n_true,
        n_predicted=n_predicted,
        n_detected=n_detected,
        n_false_alarms=int(n_false_alarms),
        mean_delay=float(np.mean(delays)) if delays else None,
        mean_absolute_delay=float(np.mean(np.abs(delays))) if delays else None,
        false_alarms_per_100=100.0 * n_false_alarms / total_events,
        n_events=int(total_events),
    )
