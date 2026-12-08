"""Идемпотентная переиндексация корпуса в pgvector (этап A, ADR-004).

Гарантии:
- upsert по chunk_id (повторный запуск не создаёт дублей);
- батчи (Settings.embedding_batch_size) с checkpoint после каждого батча
  (reindex_checkpoints): прерванный запуск возобновляется с последней позиции;
- dry-run: подсчёт работы без записи и без вызовов провайдера эмбеддингов;
- отчёт: inserted/updated/skipped/errors, длительности, run_id.

Источники:
- demo — встроенный seed-корпус (тесты/staging);
- jsonl:<path> — файл строк {"chunk_id","source_id","direction","language",
  "title","text","page"} (утверждённые источники от медицинского эксперта).
Смена embedding-модели = обязательная переиндексация; модель фиксируется в
checkpoint — при несовпадении model_id запуск поднимает ошибку.
"""

from __future__ import annotations

import asyncio
from datetime import date
import json
import logging
import time
import uuid
from dataclasses import dataclass, field

import asyncpg

from core.models import KnowledgeSource


def _pg_date(v):
    """asyncpg требует date для DATE-колонок; KnowledgeSource хранит строки ISO."""
    if v in (None, ""):
        return None
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v)[:10])
from rag.seed import SEED_CHUNKS, SEED_SOURCES

logger = logging.getLogger("rag.reindex")


@dataclass
class ReindexReport:
    run_id: str
    source: str
    dry_run: bool
    total_chunks: int = 0
    processed: int = 0
    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    errors: list = field(default_factory=list)
    batches: int = 0
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id, "source": self.source, "dry_run": self.dry_run,
            "total_chunks": self.total_chunks, "processed": self.processed,
            "inserted": self.inserted, "updated": self.updated, "skipped": self.skipped,
            "errors": self.errors[:20], "error_count": len(self.errors),
            "batches": self.batches, "duration_s": round(self.duration_s, 2),
        }


def load_corpus(source: str) -> tuple[list[KnowledgeSource], list[dict]]:
    """Возвращает (sources, chunks) для указанного источника."""
    if source == "demo":
        sources = list(SEED_SOURCES)
        chunks = [
            {"chunk_id": f"KC-{i:04d}", "source_id": sid, "direction": d,
             "language": lang, "title": "", "text": text, "page": page}
            for i, (sid, d, lang, text, page) in enumerate(SEED_CHUNKS)
        ]
        return sources, chunks
    if source.startswith("jsonl:"):
        path = source.split(":", 1)[1]
        sources_by_id: dict[str, KnowledgeSource] = {}
        chunks = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("record_type") == "source" or "status" in rec and "text" not in rec:
                    sources_by_id[rec["source_id"]] = KnowledgeSource(
                        source_id=rec["source_id"], title=rec.get("title", ""),
                        author=rec.get("author", ""), published_at=rec.get("published_at", ""),
                        updated_at=rec.get("updated_at", ""), version=rec.get("version", "1.0"),
                        language=rec.get("language", "ru"), category=rec.get("category", ""),
                        url=rec.get("url", ""), status=rec.get("status", "approved"),
                        next_review_at=rec.get("next_review_at", ""),
                    )
                else:
                    chunks.append({
                        "chunk_id": rec["chunk_id"], "source_id": rec["source_id"],
                        "direction": rec.get("direction", "other"), "language": rec.get("language", "ru"),
                        "title": rec.get("title", ""), "text": rec["text"], "page": int(rec.get("page", 1)),
                    })
        return list(sources_by_id.values()), chunks
    raise ValueError(f"unknown source: {source}")


class CorpusReindexer:
    def __init__(self, database_url: str, embedder, *, dims: int, model_id: str,
                 batch_size: int = 64) -> None:
        self.database_url = database_url
        self.embedder = embedder
        self.dims = dims
        self.model_id = model_id
        self.batch_size = max(1, batch_size)

    async def run(self, source: str, *, dry_run: bool = False, resume_run_id: str | None = None,
                  scope: str = "knowledge") -> ReindexReport:
        started = time.monotonic()
        run_id = resume_run_id or f"reidx_{uuid.uuid4().hex[:12]}"
        report = ReindexReport(run_id=run_id, source=source, dry_run=dry_run)

        sources, chunks = load_corpus(source)
        report.total_chunks = len(chunks)

        conn = await asyncpg.connect(self.database_url)
        try:
            if not dry_run:
                for s in sources:
                    await self._upsert_source(conn, s)
                await self._ensure_checkpoint_row(conn, run_id, scope, report.total_chunks)
                resume = await conn.fetchrow(
                    "SELECT * FROM reindex_checkpoints WHERE run_id=$1 AND scope=$2", run_id, scope
                )
                if resume and resume["model_id"] != self.model_id and resume["done_count"] > 0:
                    raise RuntimeError(
                        f"checkpoint {run_id}: corpus indexed with {resume['model_id']}, "
                        f"requested {self.model_id}; смена модели требует нового run"
                    )
                start_seq = resume["last_chunk_seq"] if resume else 0
                report.skipped = start_seq
                if resume:
                    # processed включает работу прошлых запусков (checkpoint);
                    # inserted/updated считаются только за текущий запуск
                    report.processed = resume["done_count"]
            else:
                start_seq = 0

            if report.skipped >= len(chunks) and not dry_run:
                report.duration_s = time.monotonic() - started
                await self._finish_checkpoint(conn, run_id, scope, report)
                return report  # уже завершён: идемпотентный повтор

            for batch_start in range(start_seq, len(chunks), self.batch_size):
                batch = chunks[batch_start:batch_start + self.batch_size]
                texts = [c["text"] for c in batch]
                if dry_run:
                    report.batches += 1
                    report.processed += len(batch)
                    continue
                vectors = await self._embed_batch_with_retry(texts)
                for c, v in zip(batch, vectors):
                    if len(v) != self.dims:
                        raise RuntimeError(f"embedder dims mismatch: {len(v)} != {self.dims}")
                    inserted = await self._upsert_chunk(conn, c, v, scope)
                    if inserted:
                        report.inserted += 1
                    else:
                        report.updated += 1
                    report.processed += 1
                report.batches += 1
                await self._save_checkpoint(conn, run_id, scope,
                                            last_seq=batch_start + len(batch), done=report.processed,
                                            inserted=report.inserted, updated=report.updated)

            if not dry_run:
                await self._finish_checkpoint(conn, run_id, scope, report)
        finally:
            await conn.close()

        report.duration_s = time.monotonic() - started
        return report

    async def _embed_batch_with_retry(self, texts: list[str]) -> list[list[float]]:
        from rag.embeddings import maybe_await

        delay = 0.5
        for attempt in range(3):
            try:
                vectors = await maybe_await(self.embedder.embed_batch(texts))
                if len(vectors) != len(texts):
                    raise RuntimeError(f"embedder returned {len(vectors)}/{len(texts)}")
                return vectors
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    raise
                logger.warning("reindex embed batch failed (%s); retry in %.1fs", exc, delay)
                await asyncio.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")

    async def _upsert_source(self, conn, s: KnowledgeSource) -> None:
        await conn.execute(
            """INSERT INTO knowledge_sources
               (source_id, title, author, published_at, updated_at, version, language,
                category, url, status, next_review_at)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
               ON CONFLICT (source_id) DO UPDATE SET
                 title=EXCLUDED.title, author=EXCLUDED.author, updated_at=EXCLUDED.updated_at,
                 version=EXCLUDED.version, language=EXCLUDED.language, category=EXCLUDED.category,
                 url=EXCLUDED.url, status=EXCLUDED.status, next_review_at=EXCLUDED.next_review_at""",
            s.source_id, s.title, s.author, _pg_date(s.published_at), _pg_date(s.updated_at),
            s.version, s.language, s.category, s.url, s.status, _pg_date(s.next_review_at),
        )

    async def _upsert_chunk(self, conn, chunk: dict, vector: list[float], scope: str) -> bool:
        """INSERT ... ON CONFLICT DO UPDATE; True если INSERT (новый), False — UPDATE."""
        vec = "[" + ",".join(f"{x:.6g}" for x in vector) + "]"
        if scope == "documents":
            row = await conn.fetchval(
                """INSERT INTO document_chunks
                   (doc_chunk_id, doc_id, user_id, session_id, text, page, embedding)
                   VALUES ($1,$2,$3,$4,$5,$6,$7::vector)
                   ON CONFLICT (doc_chunk_id) DO UPDATE SET
                     text=EXCLUDED.text, page=EXCLUDED.page, embedding=EXCLUDED.embedding
                   RETURNING (xmax = 0) AS inserted""",
                chunk["chunk_id"], chunk["source_id"], chunk.get("owner_id", ""),
                chunk.get("session_id", ""), chunk["text"], chunk["page"], vec,
            )
        else:
            row = await conn.fetchval(
                """INSERT INTO knowledge_chunks
                   (chunk_id, source_id, direction, language, title, text, page, embedding)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8::vector)
                   ON CONFLICT (chunk_id) DO UPDATE SET
                     source_id=EXCLUDED.source_id, direction=EXCLUDED.direction,
                     language=EXCLUDED.language, title=EXCLUDED.title, text=EXCLUDED.text,
                     page=EXCLUDED.page, embedding=EXCLUDED.embedding, created_at=now()
                   RETURNING (xmax = 0) AS inserted""",
                chunk["chunk_id"], chunk["source_id"], chunk["direction"], chunk["language"],
                chunk.get("title", ""), chunk["text"], chunk["page"], vec,
            )
        return bool(row)

    async def _ensure_checkpoint_row(self, conn, run_id: str, scope: str, total: int) -> None:
        await conn.execute(
            """INSERT INTO reindex_checkpoints (run_id, scope, last_chunk_seq, done_count,
               model_id) VALUES ($1, $2, 0, 0, $3) ON CONFLICT (run_id, scope) DO NOTHING""",
            run_id, scope, self.model_id,
        )

    async def _save_checkpoint(self, conn, run_id: str, scope: str, *, last_seq: int,
                               done: int, inserted: int, updated: int) -> None:
        await conn.execute(
            """UPDATE reindex_checkpoints SET last_chunk_seq=$3, done_count=$4,
               updated_count=$5, updated_at=now() WHERE run_id=$1 AND scope=$2""",
            run_id, scope, last_seq, done, inserted + updated,
        )

    async def _finish_checkpoint(self, conn, run_id: str, scope: str, report: ReindexReport) -> None:
        await conn.execute(
            """UPDATE reindex_checkpoints SET finished_at=now(), done_count=$3,
               updated_at=now() WHERE run_id=$1 AND scope=$2""",
            run_id, scope, report.processed,
        )


async def verify_no_duplicates(database_url: str, scope: str = "knowledge") -> dict:
    """Проверка идемпотентности: чанков не больше, чем уникальных chunk_id."""
    conn = await asyncpg.connect(database_url)
    try:
        table = "document_chunks" if scope == "documents" else "knowledge_chunks"
        key = "doc_chunk_id" if scope == "documents" else "chunk_id"
        total = await conn.fetchval(f"SELECT count(*) FROM {table}")
        unique = await conn.fetchval(f"SELECT count(DISTINCT {key}) FROM {table}")
        return {"table": table, "total": total, "unique": unique, "duplicates": total - unique}
    finally:
        await conn.close()
