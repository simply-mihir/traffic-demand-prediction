"""Shared fixtures."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from src.api import rate_limiter


@pytest.fixture(autouse=True)
def _fresh_rate_limit() -> Iterator[None]:
    """Each test starts with full buckets so tests cannot starve each other."""
    rate_limiter.reset()
    yield
    rate_limiter.reset()
