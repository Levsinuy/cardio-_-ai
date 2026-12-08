"""Этап A/B: идемпотентная переиндексация с checkpoint — повторный запуск не
создаёт дублей; прерванный запуск возобновляется с checkpoint (ADR-004)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import asyncpg

from rag.embeddings import HashingEmbedder
from rag.reindex import CorpusReindexer, verify_no_duplicates


def make_reindexer(url: str, batch_size: int = 8) -> CorpusReindexer:
    return CorpusReindexer(url, HashingEmbedder(256), dims=256,
                           model_id="demo-hashing-256", batch_size=batch_size)


async def test_reindex_idempotent_no_duplicates(pg_database_url, pg_migrated):
    """Запуск дважды: второй run — только UPDATE, дубликатов нет, счётчики стабильны."""
    conn = await asyncpg.connect(pg_database_url)
    try:
        await conn.execute("DELETE FROM knowledge_chunks")
        await conn.execute("DELETE FROM knowledge_sources")
        await conn.execute("DELETE FROM reindex_checkpoints")
    finally:
        await conn.close()
    rx = make_reindexer(pg_database_url)
    r1 = await rx.run("demo")
    assert r1.total_chunks == 13 and r1.inserted == 13 and r1.errors == []

    r2 = await rx.run("demo")
    assert r2.inserted == 0, "повторный запуск не должен вставлять новые чанки"
    assert r2.updated == 13
    assert r2.processed == 13

    dup = await verify_no_duplicates(pg_database_url, "knowledge")
    assert dup["duplicates"] == 0 and dup["total"] == dup["unique"] == 13

    # Повтор третьего запуска — идемпотентен
    r3 = await rx.run("demo")
    assert r3.inserted == 0 and r3.updated == 13


async def test_reindex_dry_run_no_writes(pg_database_url, pg_migrated):
    """dry-run: ничего не записывается и не вызывается провайдер эмбеддингов."""
    import asyncpg as _pg

    conn = await _pg.connect(pg_database_url)
    try:
        await conn.execute("DELETE FROM knowledge_chunks")
        await conn.execute("DELETE FROM knowledge_sources")
    finally:
        await conn.close()
    rx = make_reindexer(pg_database_url)
    report = await rx.run("demo", dry_run=True)
    assert report.total_chunks == 13 and report.processed == 13 and report.batches == 2
    conn = await asyncpg.connect(pg_database_url)
    try:
        count = await conn.fetchval("SELECT count(*) FROM knowledge_chunks")
        assert count == 0, "dry-run не должен писать в БД"
        src = await conn.fetchval("SELECT count(*) FROM knowledge_sources")
        assert src == 0
    finally:
        await conn.close()


async def test_reindex_checkpoint_resume_after_failure(pg_database_url, pg_migrated):
    """Прерывание после первого батча → возобновление по checkpoint без дублей."""
    conn = await asyncpg.connect(pg_database_url)
    try:
        await conn.execute("DELETE FROM knowledge_chunks")
        await conn.execute("DELETE FROM knowledge_sources")
        await conn.execute("DELETE FROM reindex_checkpoints")
    finally:
        await conn.close()
    rx = make_reindexer(pg_database_url, batch_size=4)
    run_id = "resume-test-run"

    # Эмбеддер падает после первых N успешных батчей (имитация обрыва)
    original = rx._embed_batch_with_retry
    state = {"batches": 0}

    async def flaky(texts):
        state["batches"] += 1
        if state["batches"] > 1:
            raise RuntimeError("provider connection lost")
        return await original(texts)

    rx._embed_batch_with_retry = flaky
    with pytest.raises(RuntimeError):
        await rx.run("demo", resume_run_id=run_id)

    conn = await asyncpg.connect(pg_database_url)
    try:
        cp = await conn.fetchrow("SELECT * FROM reindex_checkpoints WHERE run_id=$1 AND scope='knowledge'", run_id)
        assert cp is not None and cp["last_chunk_seq"] == 4, "checkpoint после первого батча сохранён"
        count = await conn.fetchval("SELECT count(*) FROM knowledge_chunks")
        assert count == 4
    finally:
        await conn.close()

    # Возобновление того же run_id: докачивает остальные 9 без дублей
    rx2 = make_reindexer(pg_database_url, batch_size=4)
    r = await rx2.run("demo", resume_run_id=run_id)
    assert r.processed == 13 and r.inserted == 9, "продолжение с checkpoint: inserted только новые"
    dup = await verify_no_duplicates(pg_database_url, "knowledge")
    assert dup["duplicates"] == 0 and dup["unique"] == 13

    # Полный повтор завершённого run — ничего не делает (идемпотентный resume)
    r2 = await rx2.run("demo", resume_run_id=run_id)
    assert r2.processed == 13 and r2.inserted == 0 and r2.updated == 0 and r2.skipped == 13


async def test_reindex_model_mismatch_guard(pg_database_url, pg_migrated):
    """Смена embedding-модели в рамках checkpoint-запуска — явная ошибка."""
    conn = await asyncpg.connect(pg_database_url)
    try:
        await conn.execute("DELETE FROM knowledge_chunks")
        await conn.execute("DELETE FROM knowledge_sources")
        await conn.execute("DELETE FROM reindex_checkpoints")
    finally:
        await conn.close()
    # Возобновление тем же run_id и той же моделью — допустимо (докачивает корпус)
    rx = make_reindexer(pg_database_url, batch_size=4)
    r = await rx.run("demo", resume_run_id="mismatch-run")
    assert r.processed == 13 and r.inserted == 13

    # Пишем в checkpoint другую модель, как будто корпус индексировался text-embedding-3-large
    conn = await asyncpg.connect(pg_database_url)
    try:
        await conn.execute(
            "UPDATE reindex_checkpoints SET done_count=5, last_chunk_seq=5, model_id='text-embedding-3-large' WHERE run_id='mismatch-run' AND scope='knowledge'"
        )
    finally:
        await conn.close()
    with pytest.raises(RuntimeError) as exc:
        await rx.run("demo", resume_run_id="mismatch-run")
    assert "text-embedding-3-large" in str(exc.value)
    # Явный новый запуск (без resume) после этого работает корректно, дубликатов нет
    rx_fresh = make_reindexer(pg_database_url, batch_size=8)
    r2 = await rx_fresh.run("demo")
    assert r2.processed == 13
    dup = await verify_no_duplicates(pg_database_url, "knowledge")
    assert dup["duplicates"] == 0 and dup["unique"] == 13
