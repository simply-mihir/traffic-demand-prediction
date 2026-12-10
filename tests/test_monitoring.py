"""Serving-time drift monitoring: PSI maths, window behaviour and the API endpoint."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api import app, get_monitor
from src.inference import classify_intensity
from src.monitoring import (
    MIN_SAMPLES,
    RequestMonitor,
    build_reference,
    psi_from_proportions,
)


def _train(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Temperature": rng.normal(18, 6, n),
            "demand": rng.gamma(1.5, 0.06, n),
            "Weather": rng.choice(["Foggy", "Rainy", "Snowy", "Sunny"], n, p=[0.1, 0.2, 0.1, 0.6]),
            "RoadType": rng.choice(["Highway", "Residential", "Street"], n, p=[0.1, 0.7, 0.2]),
            "timestamp": [f"{h}:0" for h in rng.integers(0, 24, n)],
        }
    )


def _feed(mon: RequestMonitor, df: pd.DataFrame, n: int) -> None:
    for _, r in df.head(n).iterrows():
        mon.record(
            hour=int(str(r["timestamp"]).split(":")[0]),
            temperature=float(r["Temperature"]),
            weather=str(r["Weather"]),
            road_type=str(r["RoadType"]),
            predicted=float(r["demand"]),
        )


def test_psi_is_zero_for_identical_and_grows_with_shift() -> None:
    a = np.array([0.25, 0.25, 0.25, 0.25])
    assert psi_from_proportions(a, a * 100) == 0.0
    small = psi_from_proportions(a, np.array([0.3, 0.25, 0.25, 0.2]))
    big = psi_from_proportions(a, np.array([0.7, 0.1, 0.1, 0.1]))
    assert 0 < small < 0.1 < 0.25 < big


def test_no_reference_means_disabled_not_an_error() -> None:
    rep = RequestMonitor(None).report()
    assert rep["status"] == "disabled"


def test_needs_enough_requests_before_judging() -> None:
    mon = RequestMonitor(build_reference(_train()))
    _feed(mon, _train(seed=1), MIN_SAMPLES - 1)
    assert mon.report()["status"] == "insufficient_data"


def test_same_distribution_is_stable_and_shifted_inputs_are_flagged() -> None:
    mon = RequestMonitor(build_reference(_train()))
    _feed(mon, _train(1500, seed=2), 1500)
    stable = mon.report()
    assert stable["status"] == "stable", stable
    assert set(stable["features"]) == {
        "temperature",
        "predicted_demand",
        "weather",
        "road_type",
        "hour",
    }

    mon.reset()
    shifted = _train(1500, seed=3)
    shifted["Temperature"] += 25
    shifted["Weather"] = "Snowy"
    _feed(mon, shifted, 1500)
    bad = mon.report()
    assert bad["status"] == "significant_regime_shift"
    assert bad["features"]["temperature"]["status"] == "significant_regime_shift"
    assert bad["features"]["weather"]["status"] == "significant_regime_shift"


def test_window_is_bounded() -> None:
    mon = RequestMonitor(build_reference(_train()), window=100)
    _feed(mon, _train(500, seed=4), 500)
    rep = mon.report()
    assert rep["window_size"] == 100
    assert rep["total_requests_seen"] == 500


def test_api_records_predictions_and_reports() -> None:
    client = TestClient(app)
    mon = get_monitor()
    mon.reset()
    assert client.get("/monitoring/drift").json()["window_size"] == 0
    payload: dict[str, Any] = {"geohash": "qp03qf", "hour": 8, "minute": 30, "explain": False}
    for _ in range(MIN_SAMPLES):
        assert client.post("/predict", json=payload).status_code == 200
    body = client.get("/monitoring/drift").json()
    assert body["window_size"] == MIN_SAMPLES
    assert body["status"] in {"stable", "moderate_shift", "significant_regime_shift"}
    # the monitor must not keep identifiers
    assert "qp03qf" not in str(body)
    mon.reset()


def test_console_tier_cut_points_match_the_api() -> None:
    """web/lib.js duplicates classify_intensity(); keep the two in step."""
    src = (Path(__file__).resolve().parents[1] / "web" / "lib.js").read_text(encoding="utf-8")
    cuts = [float(x) for x in re.findall(r"from: ([0-9.]+), mid", src)]
    assert cuts == [0.0, 0.05, 0.15, 0.35]
    for cut, below in zip(cuts[1:], ["low", "moderate", "high"], strict=True):
        assert classify_intensity(cut - 1e-6) == below
    assert classify_intensity(0.35) == "severe"
