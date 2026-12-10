"""Persistence baseline maths."""

from __future__ import annotations

import pandas as pd

from src.baseline import persistence_r2


def _frame(day49: list[float]) -> pd.DataFrame:
    slots = ["1:15", "1:30", "1:45", "2:0"]
    rows = [
        {"geohash": "a", "day": 48, "timestamp": t, "demand": v}
        for t, v in zip(slots, [0.1, 0.2, 0.3, 0.4])
    ]
    rows += [{"geohash": "a", "day": 49, "timestamp": t, "demand": v} for t, v in zip(slots, day49)]
    return pd.DataFrame(rows)


def test_identical_days_give_perfect_score() -> None:
    r2, n = persistence_r2(_frame([0.1, 0.2, 0.3, 0.4]))
    assert n == 4 and abs(r2 - 1.0) < 1e-12


def test_shifted_day_scores_below_one() -> None:
    r2, _ = persistence_r2(_frame([0.2, 0.3, 0.4, 0.5]))
    assert r2 < 1.0
