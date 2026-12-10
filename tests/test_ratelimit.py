"""Per-client rate limiting and the batch size cap."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from src import api
from src.ratelimit import TokenBucketLimiter, client_key, cost_for

PAYLOAD: dict[str, Any] = {"geohash": "qp03qf", "hour": 8, "minute": 30, "explain": False}


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_bucket_allows_burst_then_blocks_then_refills() -> None:
    clock = FakeClock()
    lim = TokenBucketLimiter(per_minute=60, burst=3, clock=clock)  # 1 token per second
    assert [lim.allow("a")[0] for _ in range(3)] == [True, True, True]
    ok, wait = lim.allow("a")
    assert not ok and 0 < wait <= 1.0
    clock.t += 1.0
    assert lim.allow("a")[0]
    assert lim.allow("b")[0]  # other clients are independent


def test_heavier_calls_cost_more_and_zero_cost_is_free() -> None:
    lim = TokenBucketLimiter(per_minute=60, burst=10, clock=FakeClock())
    assert lim.allow("a", cost=10)[0]
    assert not lim.allow("a", cost=1)[0]
    assert lim.allow("a", cost=0)[0]


def test_disabled_limiter_never_blocks() -> None:
    lim = TokenBucketLimiter(per_minute=0, burst=1)
    assert all(lim.allow("a", cost=50)[0] for _ in range(100))


def test_costs_and_exemptions() -> None:
    assert cost_for("/health") == 0 and cost_for("/console/app.js") == 0 and cost_for("/docs") == 0
    assert cost_for("/predict") == 1
    assert cost_for("/city/snapshot") == 2
    assert cost_for("/predict/batch") == 10


def test_client_key_uses_last_forwarded_hop_and_hides_the_address() -> None:
    a = client_key("1.1.1.1, 9.9.9.9", "10.0.0.1")
    assert a == client_key("2.2.2.2, 9.9.9.9", "10.0.0.2")
    assert a != client_key(None, "10.0.0.1")
    assert "9.9.9.9" not in a


def test_api_returns_429_with_retry_after_and_cors(monkeypatch: Any) -> None:
    monkeypatch.setattr(api, "rate_limiter", TokenBucketLimiter(per_minute=60, burst=5))
    client = TestClient(api.app)
    headers = {"Origin": "https://simply-mihir.github.io"}
    codes = [client.post("/predict", json=PAYLOAD, headers=headers).status_code for _ in range(8)]
    assert codes[:5] == [200] * 5 and set(codes[5:]) == {429}
    blocked = client.post("/predict", json=PAYLOAD, headers=headers)
    assert int(blocked.headers["retry-after"]) >= 1
    assert blocked.headers["access-control-allow-origin"] == "https://simply-mihir.github.io"
    # health checks and docs are never throttled
    assert client.get("/health").status_code == 200
    assert client.head("/health").status_code == 200
    assert client.get("/docs").status_code == 200


def test_batch_is_capped_at_500_rows() -> None:
    client = TestClient(api.app)
    ok = client.post("/predict/batch", json={"items": [PAYLOAD] * 500})
    assert ok.status_code == 200
    too_big = client.post("/predict/batch", json={"items": [PAYLOAD] * 501})
    assert too_big.status_code == 422
