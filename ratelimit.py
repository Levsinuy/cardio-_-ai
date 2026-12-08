"""Per-user и per-IP rate limiting (этап C, ADR-003).

Token bucket на пользователя и на IP. По умолчанию: 2 rps/burst 10 на
пользователя; 40 rps/burst 120 на IP. Превышение → MCPError RATE_LIMITED (429)
с Retry-After — быстрый отказ вместо зависания.

Ограничение текущей реализации: единый процесс (in-memory). Для нескольких
инстансов требуется либо sticky LB по user_id, либо Redis-реализация того же
интерфейса (docs/CAPACITY.md, допущение №7 для подтверждения заказчиком).
Интерфейс RateLimiter не привязан к storage — замена не меняет контрактов.
"""

from __future__ import annotations

import threading
import time

from core.errors import ErrorCode, MCPError


class TokenBucket:
    __slots__ = ("rate", "burst", "_tokens", "_updated")

    def __init__(self, rate: float, burst: int) -> None:
        self.rate = max(rate, 0.001)
        self.burst = max(1, burst)
        self._tokens = float(self.burst)
        self._updated = time.monotonic()

    def try_consume(self, tokens: float = 1.0) -> tuple[bool, float]:
        """(True, 0) если токен доступен, иначе (False, seconds_until_refill)."""
        now = time.monotonic()
        self._tokens = min(self.burst, self._tokens + (now - self._updated) * self.rate)
        self._updated = now
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True, 0.0
        deficit = tokens - self._tokens
        return False, deficit / self.rate


class RateLimiter:
    """Именованные бакеты (user:<id> / ip:<addr>) с периодической чисткой."""

    _SWEEP_INTERVAL_S = 300.0

    def __init__(self, name: str, rate: float, burst: int, max_buckets: int = 50000) -> None:
        self.name = name
        self.rate = rate
        self.burst = burst
        self.max_buckets = max_buckets
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.RLock()
        self._last_sweep = time.monotonic()
        self.rejected = 0

    def check(self, key: str) -> None:
        """Поднимает MCPError RATE_LIMITED, если лимит превышен."""
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self.max_buckets:
                    self._sweep(now)
                bucket = TokenBucket(self.rate, self.burst)
                self._buckets[key] = bucket
            allowed, retry_in = bucket.try_consume()
        if not allowed:
            self.rejected += 1
            raise MCPError(
                ErrorCode.RATE_LIMITED,
                "Слишком много запросов; повторите позже",
                429,
                retry_after=max(0.5, min(retry_in, 30.0)),
            )
        with self._lock:
            if now - self._last_sweep > self._SWEEP_INTERVAL_S:
                self._sweep(now)
                self._last_sweep = now

    def _sweep(self, now: float) -> None:
        # Удаляем бакеты, полностью восстановившиеся с последнего касания
        stale = []
        for key, bucket in self._buckets.items():
            refilled = bucket.burst - bucket._tokens
            if refilled <= 0 and now - bucket._updated > 600:
                stale.append(key)
        for key in stale:
            self._buckets.pop(key, None)

    def stats(self) -> dict:
        return {"buckets": len(self._buckets), "rejected": self.rejected}
