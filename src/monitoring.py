"""Serving-time input and prediction drift monitoring.

The offline drift report in ``diagnostics.py`` compares two training days. This module watches
the other side: what the deployed API is actually being asked. A small in-memory window of
recent requests is compared with a reference profile built from the training data, using the
Population Stability Index (PSI). Only anonymous feature values are kept (no geohash, no IP,
no timestamps of users), the window is bounded, and nothing is written to disk.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.diagnostics import psi_severity

REFERENCE_PATH = (
    Path(__file__).resolve().parents[1] / "app" / "artifacts" / "serving_reference.json"
)
MIN_SAMPLES = 50
WINDOW = 2000
EPS = 1e-6
N_BINS = 10
NUMERIC_FEATURES = ("temperature", "predicted_demand")
CATEGORICAL_FEATURES = ("weather", "road_type", "hour")


def psi_from_proportions(reference: np.ndarray, current: np.ndarray) -> float:
    """PSI between two proportion vectors over the same bins."""
    ref = np.clip(np.asarray(reference, dtype=float), EPS, None)
    cur = np.clip(np.asarray(current, dtype=float), EPS, None)
    ref = ref / ref.sum()
    cur = cur / cur.sum()
    return round(float(np.sum((cur - ref) * np.log(cur / ref))), 5)


def build_reference(train: pd.DataFrame) -> dict[str, Any]:
    """Summarise the training distribution into a few small vectors."""
    temp = pd.to_numeric(train["Temperature"], errors="coerce").dropna().to_numpy(dtype=float)
    demand = pd.to_numeric(train["demand"], errors="coerce").dropna().to_numpy(dtype=float)
    q = np.linspace(0.0, 1.0, N_BINS + 1)

    def edges(values: np.ndarray) -> list[float]:
        # interior cut points only, so the first and last bins are open ended
        return [float(x) for x in np.unique(np.quantile(values, q)[1:-1])]

    def shares(series: pd.Series, labels: list[str]) -> dict[str, float]:
        counts = series.value_counts(normalize=True)
        return {k: round(float(counts.get(k, 0.0)), 6) for k in labels}

    hours = train["timestamp"].astype(str).str.split(":").str[0].astype(int)
    hour_share = hours.value_counts(normalize=True)
    return {
        "n_rows": int(len(train)),
        "temperature": {"edges": edges(temp)},
        "predicted_demand": {"edges": edges(demand)},
        "weather": shares(train["Weather"].dropna(), ["Foggy", "Rainy", "Snowy", "Sunny"]),
        "road_type": shares(train["RoadType"].dropna(), ["Highway", "Residential", "Street"]),
        "hour": {str(h): round(float(hour_share.get(h, 0.0)), 6) for h in range(24)},
    }


class RequestMonitor:
    """Thread-safe bounded window of recent requests with PSI against a reference profile."""

    def __init__(self, reference: dict[str, Any] | None, window: int = WINDOW) -> None:
        self.reference = reference
        self._rows: deque[tuple[int, float, str, str, float]] = deque(maxlen=window)
        self._lock = threading.Lock()
        self.total_seen = 0

    @property
    def enabled(self) -> bool:
        return self.reference is not None

    def record(
        self, *, hour: int, temperature: float, weather: str, road_type: str, predicted: float
    ) -> None:
        with self._lock:
            self._rows.append((hour, temperature, weather, road_type, predicted))
            self.total_seen += 1

    def reset(self) -> None:
        with self._lock:
            self._rows.clear()
            self.total_seen = 0

    def _numeric_psi(self, values: np.ndarray, edges: list[float]) -> float:
        cut = np.array([-np.inf, *edges, np.inf])
        cur = np.histogram(values, bins=cut)[0].astype(float)
        ref = np.full(len(cur), 1.0 / len(cur))  # quantile bins are equally likely by construction
        return psi_from_proportions(ref, cur)

    def report(self) -> dict[str, Any]:
        with self._lock:
            rows = list(self._rows)
            total = self.total_seen
        base: dict[str, Any] = {"window_size": len(rows), "total_requests_seen": total}
        if self.reference is None:
            return {**base, "status": "disabled", "reason": "serving_reference.json not found"}
        if len(rows) < MIN_SAMPLES:
            return {
                **base,
                "status": "insufficient_data",
                "min_samples": MIN_SAMPLES,
                "features": {},
            }

        ref = self.reference
        hour = np.array([r[0] for r in rows])
        temp = np.array([r[1] for r in rows], dtype=float)
        weather = [r[2] for r in rows]
        road = [r[3] for r in rows]
        pred = np.array([r[4] for r in rows], dtype=float)

        def cat_psi(name: str, labels: list[str], observed: list[Any]) -> float:
            cur = np.array([sum(1 for o in observed if str(o) == k) for k in labels], dtype=float)
            return psi_from_proportions(np.array([ref[name][k] for k in labels]), cur)

        feats = {
            "temperature": self._numeric_psi(temp, ref["temperature"]["edges"]),
            "predicted_demand": self._numeric_psi(pred, ref["predicted_demand"]["edges"]),
            "weather": cat_psi("weather", list(ref["weather"]), weather),
            "road_type": cat_psi("road_type", list(ref["road_type"]), road),
            "hour": cat_psi("hour", list(ref["hour"]), [int(h) for h in hour]),
        }
        detail = {k: {"psi": v, "status": psi_severity(v)} for k, v in feats.items()}
        worst = max(feats.values())
        return {**base, "status": psi_severity(worst), "max_psi": worst, "features": detail}


def load_reference(path: Path = REFERENCE_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
