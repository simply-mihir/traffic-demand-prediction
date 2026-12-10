"""Small in-memory per-client rate limiter (token bucket) for the public API.

The service has no login, so a single client could otherwise hog the one CPU on the free
instance. Each client gets a bucket that refills at a steady rate; heavier endpoints cost
more tokens. State lives in process memory only and stores no more than a short-lived hash
of the client address.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections.abc import Callable

# Paths that cost nothing: health checks, config, static console and API docs.
EXEMPT_PREFIXES = ("/health", "/config", "/console", "/docs", "/redoc", "/openapi.json")
# Everything else costs 1 token unless listed here (heavier work costs more).
COSTS = {"/predict/batch": 10, "/city/snapshot": 2}
MAX_CLIENTS = 10_000


def cost_for(path: str) -> int:
    if path.startswith(EXEMPT_PREFIXES):
        return 0
    return COSTS.get(path, 1)


def client_key(forwarded_for: str | None, peer: str | None) -> str:
    """Identify a client. Behind a proxy the last X-Forwarded-For hop is the one the proxy added."""
    raw = forwarded_for.split(",")[-1].strip() if forwarded_for else (peer or "unknown")
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class TokenBucketLimiter:
    """``per_minute`` is the sustained rate, ``burst`` the bucket size. ``per_minute <= 0`` disables."""

    def __init__(
        self, per_minute: float, burst: int, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.per_minute = per_minute
        self.burst = max(1, burst)
        self._rate = per_minute / 60.0
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.per_minute > 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

    def allow(self, key: str, cost: int = 1) -> tuple[bool, float]:
        """Return (allowed, seconds to wait before retrying)."""
        if not self.enabled or cost <= 0:
            return True, 0.0
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.burst), now))
            tokens = min(float(self.burst), tokens + (now - last) * self._rate)
            if tokens >= cost:
                self._buckets[key] = (tokens - cost, now)
                allowed, wait = True, 0.0
            else:
                self._buckets[key] = (tokens, now)
                allowed, wait = False, (cost - tokens) / self._rate
            if len(self._buckets) > MAX_CLIENTS:  # drop the stalest half
                for k, _ in sorted(self._buckets.items(), key=lambda kv: kv[1][1])[
                    : MAX_CLIENTS // 2
                ]:
                    del self._buckets[k]
        return allowed, wait


def limiter_from_env() -> TokenBucketLimiter:
    """``RATE_LIMIT_PER_MIN`` (default 240, 0 turns it off) and ``RATE_LIMIT_BURST`` (default 100)."""
    return TokenBucketLimiter(
        float(os.environ.get("RATE_LIMIT_PER_MIN", "240")),
        int(os.environ.get("RATE_LIMIT_BURST", "100")),
    )
