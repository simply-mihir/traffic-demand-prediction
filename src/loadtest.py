"""Concurrent HTTP load test for a running API (standard library only).

Unlike ``benchmark.py``, which times the model in process, this sends real requests over
HTTP with several simulated users, so it also exercises serialisation, the server and the
network path. Use it against a local server or the deployed one:

    python src/loadtest.py --url http://127.0.0.1:8000 --users 10 --requests 300
    python src/loadtest.py --url https://your-api.onrender.com --users 3 --requests 60

Exit code is 1 if the error rate or the p95 latency budget is exceeded, so it can gate CI.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

HOURS = list(range(24))
WEATHER = ["Sunny", "Foggy", "Rainy", "Snowy"]
ROADS = ["Highway", "Street", "Residential"]


def _call(base: str, path: str, body: dict[str, Any] | None, timeout: float) -> tuple[float, bool]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            ok = 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        ok = False
    return (time.perf_counter() - t0) * 1000.0, ok


def _scenarios(
    base: str, geohashes: list[str], rng: random.Random, timeout: float
) -> dict[str, Callable[[], tuple[float, bool]]]:
    def predict() -> tuple[float, bool]:
        body = {
            "geohash": rng.choice(geohashes),
            "hour": rng.choice(HOURS),
            "minute": rng.choice([0, 15, 30, 45]),
            "road_type": rng.choice(ROADS),
            "weather": rng.choice(WEATHER),
            "temperature": round(rng.uniform(0, 35), 1),
            "explain": True,
        }
        return _call(base, "/predict", body, timeout)

    def snapshot() -> tuple[float, bool]:
        q = f"hour={rng.choice(HOURS)}&minute=30&weather={rng.choice(WEATHER)}&temperature=24"
        return _call(base, f"/city/snapshot?{q}", None, timeout)

    def health() -> tuple[float, bool]:
        return _call(base, "/health", None, timeout)

    return {"predict": predict, "snapshot": snapshot, "health": health}


def _pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round((len(s) - 1) * p)))]


def run(base: str, users: int, total: int, mix: dict[str, float], timeout: float) -> dict[str, Any]:
    base = base.rstrip("/")
    snap = json.loads(
        urllib.request.urlopen(f"{base}/city/snapshot?hour=8&minute=30", timeout=timeout).read()
    )
    geohashes = [c["geohash"] for c in snap["cells"]]
    names = list(mix)
    weights = [mix[n] for n in names]
    lat: dict[str, list[float]] = {n: [] for n in names}
    errors: dict[str, int] = {n: 0 for n in names}
    lock = threading.Lock()
    local = threading.local()

    def one(i: int) -> None:
        if not hasattr(local, "rng"):
            local.rng = random.Random(i)
            local.fns = _scenarios(base, geohashes, local.rng, timeout)
        name = local.rng.choices(names, weights)[0]
        ms, ok = local.fns[name]()
        with lock:
            lat[name].append(ms)
            if not ok:
                errors[name] += 1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=users) as pool:
        list(pool.map(one, range(total)))
    wall = time.perf_counter() - t0

    per: dict[str, Any] = {}
    for n in names:
        v = lat[n]
        if v:
            per[n] = {
                "n": len(v),
                "errors": errors[n],
                "p50_ms": round(_pct(v, 0.50), 1),
                "p95_ms": round(_pct(v, 0.95), 1),
                "p99_ms": round(_pct(v, 0.99), 1),
                "max_ms": round(max(v), 1),
                "mean_ms": round(statistics.fmean(v), 1),
            }
    all_ms = [x for v in lat.values() for x in v]
    n_err = sum(errors.values())
    return {
        "users": users,
        "requests": len(all_ms),
        "seconds": round(wall, 2),
        "throughput_rps": round(len(all_ms) / wall, 1),
        "error_rate": round(n_err / max(len(all_ms), 1), 4),
        "p95_ms": round(_pct(all_ms, 0.95), 1) if all_ms else 0.0,
        "per_endpoint": per,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--users", type=int, default=10, help="concurrent simulated users")
    ap.add_argument("--requests", type=int, default=300, help="total requests")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument(
        "--p95-budget-ms",
        type=float,
        default=0.0,
        help="fail if overall p95 is above this (0 = off)",
    )
    ap.add_argument("--max-error-rate", type=float, default=0.01)
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    a = ap.parse_args()

    mix = {"predict": 0.6, "snapshot": 0.3, "health": 0.1}
    res = run(a.url, a.users, a.requests, mix, a.timeout)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"{res['requests']} requests, {res['users']} users, {res['seconds']}s, {res['throughput_rps']} req/s, errors {res['error_rate']:.2%}"
        )
        print(
            f"{'endpoint':10} {'n':>5} {'err':>4} {'p50':>8} {'p95':>8} {'p99':>8} {'max':>8}  (ms)"
        )
        for n, r in res["per_endpoint"].items():
            print(
                f"{n:10} {r['n']:>5} {r['errors']:>4} {r['p50_ms']:>8} {r['p95_ms']:>8} {r['p99_ms']:>8} {r['max_ms']:>8}"
            )
    failed = res["error_rate"] > a.max_error_rate or (
        a.p95_budget_ms and res["p95_ms"] > a.p95_budget_ms
    )
    if failed:
        print("FAILED: error rate or latency budget exceeded", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
