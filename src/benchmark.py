"""Latency and throughput benchmark for TrafficDemandPredictor and FastAPI endpoints.

Run with:
    python src/benchmark.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The in-process client would otherwise hit the per-client rate limit and time 429 replies.
os.environ.setdefault("RATE_LIMIT_PER_MIN", "0")

from src.api import app  # noqa: E402
from src.inference import TrafficDemandPredictor  # noqa: E402


def _measure_ms(fn, n_runs: int) -> dict[str, float]:
    fn()  # warm-up
    times = np.empty(n_runs, dtype=float)
    for i in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "p99_ms": round(float(np.percentile(times, 99)), 2),
        "mean_ms": round(float(np.mean(times)), 2),
    }


def main() -> None:
    pred = TrafficDemandPredictor()
    client = TestClient(app)

    b_single = _measure_ms(
        lambda: pred.predict_one("qp02zt", 8, 30, road_type="Highway", lanes=4, explain=False),
        n_runs=50,
    )
    b_shap = _measure_ms(
        lambda: pred.predict_one("qp02zt", 8, 30, road_type="Highway", lanes=4, explain=True),
        n_runs=40,
    )
    b_curve = _measure_ms(
        lambda: pred.predict_24h_curve("qp02zt", "Highway", 4, "Allowed", "Yes", "Sunny", 25.0),
        n_runs=25,
    )
    b_city = _measure_ms(
        lambda: pred.predict_city_snapshot(8, 30, weather="Sunny", temperature=25.0),
        n_runs=15,
    )

    batch_payload = {
        "items": [
            {
                "geohash": gh,
                "hour": 8,
                "minute": 30,
                "road_type": "Street",
                "lanes": 3,
                "weather": "Rainy",
                "temperature": 21.0,
                "explain": False,
            }
            for gh in pred.geohashes[:250]
        ]
    }
    b_http_batch = _measure_ms(
        lambda: client.post("/predict/batch", json=batch_payload),
        n_runs=20,
    )

    city_throughput = round(len(pred.geohashes) / (b_city["p50_ms"] / 1000.0))
    batch_per_row = round(b_http_batch["p50_ms"] / 250.0, 3)

    print("Traffic Demand Inference Latency Benchmark (CPU)")
    print("=" * 72)
    print(f"{'Workload':<40} {'p50 (ms)':>9} {'p95 (ms)':>9} {'p99 (ms)':>9}")
    print("-" * 72)
    for label, stats in [
        ("Single query (point + 80% CQR)", b_single),
        ("Single query (+ exact TreeSHAP)", b_shap),
        ("24h trajectory (96 x 15m slots)", b_curve),
        (f"Full city grid ({len(pred.geohashes)} cells)", b_city),
        ("FastAPI POST /predict/batch (250 rows)", b_http_batch),
    ]:
        print(
            f"{label:<40} {stats['p50_ms']:>9.2f} {stats['p95_ms']:>9.2f} {stats['p99_ms']:>9.2f}"
        )
    print("-" * 72)
    print(
        f"Vectorized city throughput: ~{city_throughput:,} predictions/sec "
        f"| HTTP batch amortized: {batch_per_row} ms/row"
    )


if __name__ == "__main__":
    main()
