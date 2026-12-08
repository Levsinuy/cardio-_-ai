"""Backpressure-гейты (этап C, ADR-003).

При переполнении — быстрый отказ 429/503 с Retry-After вместо зависания
и вместо бесконечной очереди: у LLM-вызовов и тяжёлых RAG-операций конечный
бюджет ожидания. Гейты НЕ применяются к safety (priority over limits) и к
дешёвым операциям лимитов.

Наблюдаемость: active/waiters экспортируются в /metrics (cardio_gate_active,
cardio_gate_waiters).
"""

from __future__ import annotations

import asyncio

from core.errors import ErrorCode, MCPError
from core.metrics import METRICS


class Gate:
    def __init__(self, name: str, size: int, wait_s: float = 0.5) -> None:
        if size < 1:
            raise ValueError(f"gate {name}: size must be >= 1")
        self.name = name
        self.size = size
        self.wait_s = wait_s
        self._sem = asyncio.Semaphore(size)
        self._waiters = 0
        self._active = 0
        self._rejected = 0

    async def acquire(self, wait_s: float | None = None) -> None:
        self._waiters += 1
        METRICS.gauge("cardio_gate_waiters", "Backpressure gate waiters").set(self._waiters, gate=self.name)
        started = asyncio.get_event_loop().time()
        try:
            try:
                await asyncio.wait_for(self._sem.acquire(), timeout=(wait_s if wait_s is not None else self.wait_s))
            except asyncio.TimeoutError:
                self._rejected += 1
                METRICS.counter("cardio_rate_limited_total", "Requests rejected by rate limiting / backpressure").inc(gate=self.name)
                raise MCPError(
                    ErrorCode.SERVICE_OVERLOADED,
                    f"{self.name}: перегрузка, попробуйте повторить позже",
                    503,
                    retry_after=2,
                ) from None
        finally:
            self._waiters -= 1
            METRICS.gauge("cardio_gate_waiters", "Backpressure gate waiters").set(self._waiters, gate=self.name)
        self._active += 1
        METRICS.gauge("cardio_gate_active", "Backpressure gate active holders").set(self._active, gate=self.name)

    def release(self) -> None:
        self._active -= 1
        METRICS.gauge("cardio_gate_active", "Backpressure gate active holders").set(self._active, gate=self.name)
        self._sem.release()

    @property
    def stats(self) -> dict:
        return {"active": self._active, "waiters": self._waiters, "rejected": self._rejected, "size": self.size}

    def __repr__(self) -> str:  # pragma: no cover
        return f"Gate({self.name}, {self._active}/{self.size}, waiters={self._waiters})"


class GateContext:
    """async with gate_ctx(gate): ... — acquire с бюджетом ожидания."""

    def __init__(self, gate: Gate, wait_s: float | None = None) -> None:
        self.gate = gate
        self.wait_s = wait_s

    async def __aenter__(self) -> "GateContext":
        await self.gate.acquire(self.wait_s)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.gate.release()
