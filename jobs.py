"""Фоновые jobs (этап B): ретеншн документов/аудита и автосоздание партиций.

- RetentionWorker: раз в Settings.retention_job_interval_s удаляет документы с
  истёкшим TTL (expires_at < now, Settings.document_retention_days), каждое
  удаление аудируется; подрезает audit-логи старше Settings.history_retention_days
  (политика ретеншена журналов); подчищает просроченные staging-файлы.
- PartitionMaintenance: при старте и раз в сутки создаёт месячные партиции
  messages / audit_events / mcp_calls на Settings.partition_autocreate_months
  вперёд (идемпотентно, IF NOT EXISTS).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from core.metrics import METRICS

logger = logging.getLogger("jobs")


class RetentionWorker:
    def __init__(self, storage, settings, audit, staging_dir: str | None = None) -> None:
        self.storage = storage
        self.settings = settings
        self.audit = audit
        self.staging_dir = staging_dir
        self._task: asyncio.Task | None = None
        self._stopped = asyncio.Event()

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run(), name="retention-worker")

    async def stop(self) -> None:
        self._stopped.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        while not self._stopped.is_set():
            try:
                await self.run_once()
            except Exception as exc:  # noqa: BLE001 — job переживает ошибку итерации
                logger.exception("retention run failed: %s", exc)
            try:
                await asyncio.wait_for(self._stopped.wait(), timeout=self.settings.retention_job_interval_s)
            except asyncio.TimeoutError:
                pass

    async def run_once(self) -> dict:
        now = datetime.now(timezone.utc)
        removed = await self.storage.delete_expired_documents(now)
        for doc in removed:
            self.audit.record(
                "document_retention_delete", "success", 0.0,
                user_id=doc.user_id, session_id=doc.session_id,
                doc_id=doc.id, removed_chunks="via_cascade",
            )
        if removed:
            METRICS.counter("cardio_retention_documents_removed", "Documents removed by retention job").inc(len(removed))
            logger.info("retention: removed %s expired documents", len(removed))

        audit_cutoff = now - timedelta(days=self.settings.history_retention_days)
        audit_removed = await self.storage.delete_audit_before(audit_cutoff)
        if audit_removed:
            logger.info("retention: pruned %s audit events older than %s", audit_removed, audit_cutoff)

        staging_removed = self._purge_staging(now)
        return {"documents_removed": len(removed), "audit_removed": audit_removed,
                "staging_files_removed": staging_removed}

    def _purge_staging(self, now: datetime) -> int:
        if not self.staging_dir:
            return 0
        import os
        import time as _time

        removed = 0
        ttl = self.settings.document_retention_days * 86400
        try:
            names = os.listdir(self.staging_dir)
        except OSError:
            return 0
        for name in names:
            path = os.path.join(self.staging_dir, name)
            try:
                if now.timestamp() - os.path.getmtime(path) > ttl:
                    os.unlink(path)
                    removed += 1
            except OSError:
                continue
        return removed


class PartitionMaintenance:
    TABLES = ("messages", "audit_events", "mcp_calls")

    def __init__(self, pool, months_ahead: int = 3) -> None:
        self.pool = pool
        self.months_ahead = max(1, months_ahead)
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run(), name="partition-maintenance")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        await self.ensure_partitions()
        while True:
            await asyncio.sleep(86400)
            await self.ensure_partitions()

    async def ensure_partitions(self) -> list[str]:
        created: list[str] = []
        now = datetime.now(timezone.utc)
        for offset in range(0, self.months_ahead + 1):
            year = now.year + (now.month - 1 + offset) // 12
            month = (now.month - 1 + offset) % 12 + 1
            start = datetime(year, month, 1)
            ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
            end = datetime(ny, nm, 1)
            for table in self.TABLES:
                name = f"{table}_{year}_{month:02d}"
                exists = await self.pool.fetchval(
                    "SELECT 1 FROM pg_class WHERE relname=$1", name
                )
                if exists:
                    continue
                await self.pool.execute(
                    f"""CREATE TABLE IF NOT EXISTS {name} PARTITION OF {table}
                        FOR VALUES FROM ('{start.isoformat()}') TO ('{end.isoformat()}')"""
                )
                created.append(name)
        if created:
            logger.info("partitions created: %s", ", ".join(created))
        return created
