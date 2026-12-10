"""Naive persistence baseline: predict a slot with the same slot from the reference day.

This is the yardstick the forward holdout has to beat. It uses the same window as the
production forward-holdout evaluation (Day 49 01:15 to 02:00, minutes 75 to 120).

    python src/baseline.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]


def _minute_of_day(timestamp: pd.Series) -> pd.Series:
    parts = timestamp.astype(str).str.split(":", expand=True).astype(int)
    return parts[0] * 60 + parts[1]


def persistence_r2(
    train: pd.DataFrame, ref_day: int = 48, eval_day: int = 49, lo: int = 75, hi: int = 120
) -> tuple[float, int]:
    """R² of copying ``ref_day`` demand for the same cell and slot onto ``eval_day``.

    Returns ``(r2, n_rows)`` for rows of ``eval_day`` whose minute of day lies in ``[lo, hi]``
    and that have a reference value.
    """
    df = train.assign(mod=_minute_of_day(train["timestamp"]))
    ref = df[df["day"] == ref_day].groupby(["geohash", "mod"])["demand"].mean().rename("ref")
    cur = df[(df["day"] == eval_day) & df["mod"].between(lo, hi)]
    joined = cur.merge(ref.reset_index(), on=["geohash", "mod"], how="inner")
    y = joined["demand"].to_numpy(dtype=float)
    p = joined["ref"].to_numpy(dtype=float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot, len(joined)


def main() -> None:
    train = pd.read_csv(_ROOT / "data" / "train.csv")
    r2, n = persistence_r2(train)
    print(
        f"persistence baseline on Day 49 01:15-02:00: R2 = {r2:.4f} (accuracy {100 * r2:.2f}), n = {n}"
    )


if __name__ == "__main__":
    main()
