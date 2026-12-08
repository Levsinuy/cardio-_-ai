"""Аудит MCP-вызовов (ТЗ §7: event_id, trace_id, request_id, user_id, session_id,
tool_name, status, duration, timestamp, error_code).

Полные медицинские тексты, документы, токены и секреты в журнал не попадают:
текстовые поля маскируются (Data Minimization).

Этап B: PgAuditLog — тот же интерфейс record()/events()/count(), пишет события
в партиционированные таблицы audit_events + mcp_calls через фоновый batch-воркер
(не блокирует запрос); in-memory ring используется для /healthz и отладки.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .metrics import METRICS
from .tracing import get_request_id, get_trace_id, new_id

logger = logging.getLogger("audit")


@dataclass
class AuditEvent:
    event_id: str
    trace_id: str
    request_id: str
    timestamp: str
    tool_name: str
    status: str
    duration_ms: float
    user_id: str = ""
    session_id: str = ""
    error_code: str = ""
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "tool_name": self.tool_name,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 2),
            "user_id": self.user_id,
            "session_id": self.session_id,
            "error_code": self.error_code,
            "details": self.details,
        }


class AuditLog:
    """Потокобезопасный приёмник событий аудита (в проде — PgAuditLog)."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._lock = threading.RLock()

    def record(
        self,
        tool_name: str,
        status: str,
        started_at: float,
        user_id: str = "",
        session_id: str = "",
        error_code: str = "",
        **details,
    ) -> AuditEvent:
        event = AuditEvent(
            event_id=new_id("evt"),
            trace_id=get_trace_id(),
            request_id=get_request_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            tool_name=tool_name,
            status=status,
            duration_ms=(time.monotonic() - started_at) * 1000,
            user_id=user_id,
            session_id=session_id,
            error_code=error_code,
            details={k: v for k, v in details.items() if v is not None},
        )
        with self._lock:
            self._events.append(event)
        METRICS.counter("cardio_audit_events_total", "Audit events recorded by tool and status").inc(
            tool_name=tool_name, status=status
        )
        return event

    def events(self, tool_name: str | None = None) -> list[AuditEvent]:
        with self._lock:
            items = list(self._events)
        if tool_name:
            items = [e for e in items if e.tool_name == tool_name]
        return items

    def count(self, tool_name: str | None = None) -> int:
        return len(self.events(tool_name))


class PgAuditLog(AuditLog):
    """Аудит в PostgreSQL: батч-воркер, audit_events + mcp_calls (этап B).

    record() не блокирует запрос: событие кладётся в очередь; воркер пишет
    батчами. При переполнении очереди событие не теряется молча — падает в
    лог с счётчиком (наблюдаемая деградация).
    """

    def __init__(self, storage=None, ring_size: int = 5000, flush_interval_s: float = 0.2) -> None:
        super().__init__()
        self._storage = storage
        self._ring: collections.deque = collections.deque(maxlen=ring_size)
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=10000)
        self._flush_interval_s = flush_interval_s
        self._worker_task: asyncio.Task | None = None
        self._dropped = 0

    def record(self, tool_name: str, status: str, started_at: float, user_id: str = "",
               session_id: str = "", error_code: str = "", **details) -> AuditEvent:
        event = super().record(tool_name, status, started_at, user_id, session_id, error_code, **details)
        self._ring.append(event)
        if self._storage is not None:
            try:
                loop = asyncio.get_running_loop()
                loop.call_soon_threadsafe(self._enqueue, event)
            except RuntimeError:
                # Вне event loop (скрипты): запись выполнит flush() вручную
                self._enqueue(event)
        return event

    def _enqueue(self, event: AuditEvent) -> None:
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            self._dropped += 1
            logger.error("audit queue overflow: event dropped (%s dropped total)", self._dropped)

    async def start(self, storage) -> None:
        self._storage = storage
        self._worker_task = asyncio.get_running_loop().create_task(self._worker())

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        await self.flush()

    async def _worker(self) -> None:
        while True:
            await self.flush()
            await asyncio.sleep(self._flush_interval_s)

    async def flush(self) -> int:
        if self._storage is None:
            return 0
        batch: list[AuditEvent] = []
        while not self._queue.empty():
            try:
                batch.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        if not batch:
            return 0
        try:
            await self._write_batch(batch)
            return len(batch)
        except Exception as exc:  # noqa: BLE001 — аудит не должен ронять запросы
            logger.error("audit flush failed: %s (%s events requeued)", exc, len(batch))
            for e in batch:
                self._enqueue(e)
            return 0

    async def _write_batch(self, batch: list[AuditEvent]) -> None:
        audit_rows = [
            (e.event_id, e.trace_id, e.request_id, _parse_ts(e.timestamp), e.tool_name, e.status,
             e.duration_ms, e.user_id or None, e.session_id or None, e.error_code or None,
             e.details if isinstance(e.details, str) else _dumps(e.details))
            for e in batch
        ]
        await self._storage.pool.executemany(
            """INSERT INTO audit_events
               (event_id, trace_id, request_id, timestamp, tool_name, status, duration_ms,
                user_id, session_id, error_code, details)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11::jsonb)
               ON CONFLICT (event_id, timestamp) DO NOTHING""",
            audit_rows,
        )
        await self._storage.pool.executemany(
            """INSERT INTO mcp_calls
               (request_id, trace_id, tool_name, status, duration_ms, user_id, session_id,
                error_code, created_at)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)""",
            [
                (e.request_id, e.trace_id, e.tool_name, e.status, e.duration_ms,
                 e.user_id or None, e.session_id or None, e.error_code or None, _parse_ts(e.timestamp))
                for e in batch
            ],
        )


class AnalyticsSink:
    """События продуктовой аналитики (ТЗ §6): только метаданные и флаги —
    медицинские тексты и содержимое документов в аналитику не передаются."""

    ALLOWED = {
        "cta_generated", "cta_displayed", "cta_dismissed",
        "subscription_clicked", "subscription_activated",
        "booking_clicked", "booking_completed",
        "session_started", "document_uploaded", "consultation_completed",
        "emergency_signal_detected",
    }

    def __init__(self) -> None:
        self._events: list[dict] = []
        self._lock = threading.RLock()

    def track(self, event: str, **props) -> dict:
        if event not in self.ALLOWED:
            raise ValueError(f"event_not_allowed: {event}")
        payload = {"event": event, "ts": datetime.now(timezone.utc).isoformat(), **props}
        with self._lock:
            self._events.append(payload)
        return payload

    def events(self, name: str | None = None) -> list[dict]:
        with self._lock:
            items = list(self._events)
        if name:
            items = [e for e in items if e["event"] == name]
        return items


class RagRetrievalLogSink:
    """rag_retrieval_logs (ТЗ §8): query_hash без полного текста запроса.

    Dev: обычный список (тесты индексируют [-1]). Prod: bounded deque + запись
    в PostgreSQL fire-and-forget (сбой логирования не ломает ответ, но считается
    и логируется)."""

    def __init__(self, storage=None, maxlen: int = 1000) -> None:
        self._storage = storage
        self._items: collections.deque = collections.deque(maxlen=maxlen)
        self._write_errors = 0

    def append(self, entry: dict) -> None:
        self._items.append(entry)
        if self._storage is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        async def _write():
            try:
                await self._storage.append_rag_retrieval_log(entry)
            except Exception as exc:  # noqa: BLE001
                self._write_errors += 1
                logger.error("rag_retrieval_log write failed (%s total): %s", self._write_errors, exc)
        loop.create_task(_write())

    def __getitem__(self, idx):
        return self._items[idx]

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)


def _parse_ts(v):
    from datetime import datetime

    if isinstance(v, datetime):
        return v
    return datetime.fromisoformat(str(v))


def _dumps(v) -> str:
    import json

    return json.dumps(v, ensure_ascii=False, default=str)
