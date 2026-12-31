"""Agent-level tracing, P50/P95/P99 latency separation, circuit breaker, and provider vs estimated cost tracking."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

# Reference pricing tier ($0.15 / 1M input tokens, $0.60 / 1M output tokens)
ESTIMATED_INPUT_USD_PER_1M = 0.15
ESTIMATED_OUTPUT_USD_PER_1M = 0.60


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text or "") / 4))


def compute_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return round(
        (prompt_tokens / 1_000_000.0) * ESTIMATED_INPUT_USD_PER_1M
        + (completion_tokens / 1_000_000.0) * ESTIMATED_OUTPUT_USD_PER_1M,
        6,
    )


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(ordered[int(k)], 3)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 3)


class CircuitBreaker:
    """Thread-safe circuit breaker for external LLM / Memory providers."""

    def __init__(self, name: str, failure_threshold: int = 3, reset_timeout_secs: float = 30.0) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_timeout_secs = reset_timeout_secs
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> str:
        with self._lock:
            if self._failures >= self.failure_threshold:
                if (time.monotonic() - self._opened_at) >= self.reset_timeout_secs:
                    return "HALF_OPEN"
                return "OPEN"
            return "CLOSED"

    def allow_request(self) -> bool:
        return self.state != "OPEN"

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = 0.0

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()
