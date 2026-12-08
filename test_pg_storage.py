"""Этап B: PostgreSQL-репозитории — атомарность резерва под конкурентностью,
идемпотентность списания, ретеншн. Запускается против реального PostgreSQL."""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import asyncpg
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import ErrorCode, MCPError
from core.limits import LimitService
from core.models import ConsultationSession, ConsultationStatus
from core.repositories import utcnow
from core.storage_pg import PgStorage
from tests.pg_env import make_pg_settings  # noqa: F401


async def _fresh_storage(pg_pool, pg_database_url):
    from tests.conftest import wipe_pg_data

    await wipe_pg_data(pg_pool)
    st = PgStorage(pg_database_url, pool=pg_pool)
    return st


def _limits_service(st):
    from core.limits import LimitService

    return LimitService(st, make_pg_settings())


# ---------- AC-03 в PostgreSQL: конкурентный резерв последнего слота ----------

async def test_pg_atomic_reserve_concurrent_no_overspend(pg_storage, pg_pool, pg_database_url):
    """N=24 параллельных резерва при remaining=1: ровно один успешен,
    reserved_count == 1 — атомарность через SELECT ... FOR UPDATE."""
    from tests.conftest import wipe_pg_data

    await wipe_pg_data(pg_pool)
    service = _limits_service(pg_storage)
    uid = "ac03-pg-user"
    await pg_storage.ensure_user(uid)
    # Уникальная сессия на каждый запрос: единственная точка конкуренции — строка лимита
    for i in range(24):
        await pg_storage.create_session(ConsultationSession(
            id=f"ac03pg-s{i}", user_id=uid, direction="other",
            started_at=utcnow(), last_activity_at=utcnow(),
        ))

    # used=2 из 3 → remaining=1
    start, end = service.current_period()
    period = await pg_storage.get_or_create_period(uid, start, end, 3, "free")
    period.used_count = 2
    await pg_storage.save_period(period)

    results = await asyncio.gather(*[
        _reserve(pg_storage, uid, f"ac03pg-s{i}", f"idem-ac03pg-{i}")
        for i in range(24)
    ], return_exceptions=True)

    ok = [r for r in results if isinstance(r, dict)]
    limit_err = [r for r in results if isinstance(r, MCPError) and r.code == ErrorCode.LIMIT_EXCEEDED]
    assert len(ok) == 1, f"резерв должен получить ровно один запрос: {len(ok)} succeeded"
    assert len(limit_err) == 23, f"остальные 23 — LIMIT_EXCEEDED, got {len(limit_err)}"
    period_after = await pg_storage.get_or_create_period(uid, start, end, 3, "free")
    assert period_after.reserved_count == 1


async def _reserve(st, uid, sid, key):
    service = _limits_service(st)
    return await service.reserve_consultation(uid, sid, key)


# ---------- AC-04 в PostgreSQL: идемпотентность под конкурентностью ----------

async def test_pg_atomic_log_idempotent_concurrent(pg_storage, pg_pool):
    """24 параллельных log_consultation с одним ключом → ровно одно списание."""
    from tests.conftest import wipe_pg_data

    await wipe_pg_data(pg_pool)
    service = _limits_service(pg_storage)
    uid = "ac04-pg-user"
    await pg_storage.ensure_user(uid)
    sid = "ac04pg-s"
    await pg_storage.create_session(ConsultationSession(id=sid, user_id=uid, direction="ihd",
                                                        started_at=utcnow(), last_activity_at=utcnow()))
    reservation = await service.reserve_consultation(uid, sid, "reserve-idem-pg")
    consultation_id = reservation["reservation_id"]

    results = await asyncio.gather(*[
        service.log_consultation(uid, "ihd", sid, consultation_id, "charge-idem-pg")
        for _ in range(24)
    ], return_exceptions=True)
    ok = [r for r in results if isinstance(r, dict)]
    errs = [r for r in results if isinstance(r, MCPError)]
    assert len(errs) == 0, errs
    assert len(ok) == 24
    assert all(r["consultation_id"] == consultation_id and r["charged"] for r in ok)

    start, end = service.current_period()
    period = await pg_storage.get_or_create_period(uid, start, end, 3, "free")
    assert period.used_count == 1, "ровно одно списание при 24 параллельных повторах"
    assert period.reserved_count == 0

    # Повтор с другим ключом на уже списанную консультацию → CONSULTATION_ALREADY_LOGGED
    with pytest.raises(MCPError) as exc:
        await service.log_consultation(uid, "ihd", sid, consultation_id, "charge-idem-other")
    assert exc.value.code == ErrorCode.CONSULTATION_ALREADY_LOGGED


async def test_pg_reserve_idempotent_duplicate_key(pg_storage, pg_pool):
    """reserve с тем же idempotency_key возвращает тот же reservation_id (AC-04)."""
    from tests.conftest import wipe_pg_data

    await wipe_pg_data(pg_pool)
    service = _limits_service(pg_storage)
    uid = "dup-pg-user"
    await pg_storage.ensure_user(uid)
    sid = "dup-pg-s"
    await pg_storage.create_session(ConsultationSession(id=sid, user_id=uid, direction="other",
                                                        started_at=utcnow(), last_activity_at=utcnow()))
    r1 = await service.reserve_consultation(uid, sid, "dup-key")
    r2 = await service.reserve_consultation(uid, sid, "dup-key")
    assert r1["reservation_id"] == r2["reservation_id"]
    # Второй резерв той же сессии другим ключом → ALREADY_RESERVED
    with pytest.raises(MCPError) as exc:
        await service.reserve_consultation(uid, sid, "dup-key-2")
    assert exc.value.code == ErrorCode.ALREADY_RESERVED


async def test_pg_release_restores_slot(pg_storage, pg_pool):
    """RELEASE: reserved_count уменьшается, статус консультации CANCELLED."""
    from tests.conftest import wipe_pg_data

    await wipe_pg_data(pg_pool)
    service = _limits_service(pg_storage)
    uid = "rel-pg-user"
    await pg_storage.ensure_user(uid)
    sid = "rel-pg-s"
    await pg_storage.create_session(ConsultationSession(id=sid, user_id=uid, direction="other",
                                                        started_at=utcnow(), last_activity_at=utcnow()))
    r = await service.reserve_consultation(uid, sid, "rel-key")
    start, end = service.current_period()
    period = await pg_storage.get_or_create_period(uid, start, end, 3, "free")
    assert period.reserved_count == 1

    released = await service.release_reservation(r["reservation_id"], "no_meaningful_answer")
    assert released["released"] is True and released["status"] == ConsultationStatus.CANCELLED
    period2 = await pg_storage.get_or_create_period(uid, start, end, 3, "free")
    assert period2.reserved_count == 0


# ---------- Базовые репозитории ----------

async def test_pg_repositories_crud(pg_storage, pg_pool):
    from tests.conftest import wipe_pg_data

    await wipe_pg_data(pg_pool)
    st = pg_storage
    user = await st.ensure_user("crud-user", "ext-1")
    assert user.id == "crud-user" and user.external_id == "ext-1"
    with pytest.raises(MCPError) as exc:
        await st.get_user("no-such-user")
    assert exc.value.code == ErrorCode.USER_NOT_FOUND

    session = await st.create_session(ConsultationSession(id="crud-s", user_id="crud-user",
                                                          direction="arrhythmia", started_at=utcnow(),
                                                          last_activity_at=utcnow()))
    loaded = await st.get_session("crud-s")
    assert loaded.direction == "arrhythmia" and loaded.consultation_id is None

    from core.models import Message
    await st.add_message(Message(id="crud-m1", session_id="crud-s", role="user", content="вопрос", created_at=utcnow()))
    msgs = await st.get_messages("crud-s")
    assert len(msgs) == 1 and msgs[0].metadata == {}

    # Документ + чанки + счётчик + удаление (CASCADE)
    from core.models import DocumentChunk, DocumentStatus, UploadedDocument
    doc = UploadedDocument(id="crud-doc", user_id="crud-user", session_id="crud-s",
                           file_name="t.txt", mime_type="text/plain", storage_path="private://t",
                           status=DocumentStatus.PROCESSED, created_at=utcnow(), size_bytes=10)
    await st.add_document(doc)
    chunks = [DocumentChunk(doc_chunk_id="crud-doc-c0", doc_id="crud-doc", user_id="crud-user",
                            session_id="crud-s", text="текст", page=1, created_at=utcnow())]
    await st.add_document_chunks("crud-doc", chunks)
    assert await st.count_document_chunks("crud-doc") == 1
    await st.delete_document("crud-doc")
    assert await st.get_document("crud-doc") is None
    assert await st.count_document_chunks("crud-doc") == 0  # CASCADE

    # Knowledge source
    from core.models import KnowledgeSource
    await st.add_knowledge_source(KnowledgeSource(
        source_id="SRC-CRUD", title="t", author="a", published_at="2025-01-01",
        updated_at="2025-06-01", version="1.0", language="ru", category="c",
        url="internal://x", status="approved", next_review_at="2026-01-01"))
    src = await st.get_knowledge_source("SRC-CRUD")
    assert src.status == "approved" and src.published_at.startswith("2025-01-01")


# ---------- Ретеншн (этап B) ----------

async def test_pg_retention_deletes_expired_documents(pg_storage, pg_pool):
    """TTL 30 дней: истёкшие документы удаляются вместе с чанками; свежие остаются."""
    from tests.conftest import wipe_pg_data

    await wipe_pg_data(pg_pool)
    st = pg_storage
    await st.ensure_user("ret-user")
    sid = "ret-s"
    await st.create_session(ConsultationSession(id=sid, user_id="ret-user", direction="other",
                                                started_at=utcnow(), last_activity_at=utcnow()))
    from core.models import DocumentChunk, DocumentStatus, UploadedDocument

    old = UploadedDocument(id="ret-old", user_id="ret-user", session_id=sid, file_name="old.txt",
                           mime_type="text/plain", storage_path="private://old",
                           status=DocumentStatus.PROCESSED, created_at=utcnow() - timedelta(days=40),
                           expires_at=utcnow() - timedelta(days=1), size_bytes=10)
    fresh = UploadedDocument(id="ret-fresh", user_id="ret-user", session_id=sid, file_name="new.txt",
                             mime_type="text/plain", storage_path="private://new",
                             status=DocumentStatus.PROCESSED, created_at=utcnow(),
                             expires_at=utcnow() + timedelta(days=29), size_bytes=10)
    await st.add_document(old)
    await st.add_document(fresh)
    await st.add_document_chunks("ret-old", [DocumentChunk(doc_chunk_id="ret-old-c0", doc_id="ret-old",
                                                           user_id="ret-user", session_id=sid, text="x", page=1)])
    await st.add_document_chunks("ret-fresh", [DocumentChunk(doc_chunk_id="ret-fresh-c0", doc_id="ret-fresh",
                                                             user_id="ret-user", session_id=sid, text="x", page=1)])

    removed = await st.delete_expired_documents(utcnow())
    assert [d.id for d in removed] == ["ret-old"]
    assert await st.get_document("ret-old") is None
    assert await st.count_document_chunks("ret-old") == 0
    assert await st.get_document("ret-fresh") is not None
    assert await st.count_document_chunks("ret-fresh") == 1

    # RetentionWorker: аудит удаления + идемпотентный повторный прогон
    from core.audit import AuditLog
    from core.jobs import RetentionWorker
    from tests.pg_env import make_pg_settings

    audit = AuditLog()
    worker = RetentionWorker(st, make_pg_settings(), audit)
    report = await worker.run_once()
    assert report["documents_removed"] == 0  # второй прогон ничего не удаляет
    report2 = await worker.run_once()
    assert report2["documents_removed"] == 0


async def test_pg_webhook_and_subscription_flows(pg_storage, pg_pool):
    """webhook idempotency + подписки на PostgreSQL."""
    from tests.conftest import wipe_pg_data

    await wipe_pg_data(pg_pool)
    st = pg_storage
    service = _limits_service(st)
    await st.ensure_user("wh-pg-user")

    assert await st.has_webhook_event("evt-pg-1") is False
    await st.put_webhook_event("evt-pg-1", {"type": "subscription_activated", "user_id": "wh-pg-user"})
    assert await st.has_webhook_event("evt-pg-1") is True
    await st.put_webhook_event("evt-pg-1", {})  # повтор не падает

    from datetime import datetime
    result = await service.apply_subscription_activated("wh-pg-user", "premium", None)
    assert result["plan"] == "premium"
    sub = await st.get_subscription("wh-pg-user")
    assert sub.active is True
    user = await st.get_user("wh-pg-user")
    assert user.plan == "premium"

    expired = await service.apply_subscription_expired("wh-pg-user")
    assert expired["plan"] == "free"
    user2 = await st.get_user("wh-pg-user")
    assert user2.plan == "free"


async def test_pg_migrations_idempotent(pg_database_url):
    """Повторный запуск мигратора не меняет схему и не падает."""
    from db.migrate import migrate

    params = {"VECTOR_DIMS": "256", "HNSW_M": "16", "HNSW_EF_CONSTRUCTION": "64", "FTS_CONFIG": "russian"}
    r1 = await migrate(pg_database_url, params)
    r2 = await migrate(pg_database_url, params)
    assert r2["applied"] == r1["applied"]  # тот же список — идемпотентно

    conn = await asyncpg.connect(pg_database_url)
    try:
        tables = await conn.fetch(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='public' AND table_name IN ('users','messages','audit_events','mcp_calls','idempotency_results','reindex_checkpoints')"
        )
        assert len(tables) == 6
        # Партиционирование подтверждено
        for t in ("messages", "audit_events", "mcp_calls"):
            strategy = await conn.fetchval(
                "SELECT partstrat FROM pg_partitioned_table WHERE partrelid = $1::regclass", t
            )
            assert strategy in ("r", b"r"), f"{t} должен быть RANGE-партиционирован"
        # HNSW-индексы
        hnsw = await conn.fetchval(
            "SELECT count(*) FROM pg_indexes WHERE indexdef LIKE '%hnsw%'"
        )
        assert hnsw >= 2
    finally:
        await conn.close()


async def test_partition_maintenance_creates_partitions(pg_database_url):
    """PartitionMaintenance создаёт месячные партиции на N месяцев вперёд."""
    from core.jobs import PartitionMaintenance
    import asyncpg

    pool = await asyncpg.create_pool(pg_database_url, min_size=1, max_size=2)
    try:
        maint = PartitionMaintenance(pool, months_ahead=3)
        created = await maint.ensure_partitions()
        assert created  # что-то создано
        again = await maint.ensure_partitions()
        assert again == []  # повтор — идемпотентен
        conn = await pool.acquire()
        try:
            count = await conn.fetchval(
                "SELECT count(*) FROM pg_class WHERE relname LIKE 'messages_%' AND relkind='p' OR relname LIKE 'messages_2%'"
            )
            assert count >= 4  # текущий + 3 вперед
        finally:
            await pool.release(conn)
    finally:
        await pool.close()
