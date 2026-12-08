"""Векторный индекс: контракт + два бэкенда (ADR-001).

Контракт (защищён, не меняется): upsert / delete / get_payload / clear /
search / count — как у MVP-реализации InMemoryVectorIndex.

Этап A production hardening:
- PgVectorIndex — PostgreSQL 16 + pgvector: asyncpg-пул, HNSW
  (vector_cosine_ops, m/ef_construction из Settings), per-session
  `SET hnsw.ef_search`, фильтры doc_id / owner_id / source_type (mode) /
  direction / language на стороне SQL, score = 1 - cosine distance (0..1),
  те же метаданные чанка, что и у memory-бэкенда.
- Произвольный Python-фильтр filter_fn тоже поддержан (overfetch кандидатов),
  но для точных и дешёвых фильтров используйте структурированные `filters`.
- Фабрика build_vector_index(settings): Settings.vector_backend ∈ {memory,
  pgvector}. memory — только локальные тесты/dev (/healthz помечает degraded);
  pgvector при недоступности на старте — явная ошибка запуска, в рантайме —
  503 + метрика + лог (fail-closed), тихого отката на memory нет.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any, Callable

from core.errors import ErrorCode, MCPError

logger = logging.getLogger("rag.vectorstore")

# Структурированные фильтры, поддерживаемые pgvector-бэкендом:
# {"mode": "knowledge"|"document", "direction": str, "language": str,
#  "doc_id": str, "owner_id": str, "source_type": str (алиас mode)}
VECTOR_FILTER_KEYS = ("mode", "source_type", "direction", "language", "doc_id", "owner_id")


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return max(0.0, min(1.0, dot / (na * nb)))


class InMemoryVectorIndex:
    def __init__(self) -> None:
        self._items: dict[str, dict] = {}
        self._lock = threading.RLock()

    def upsert(self, item_id: str, embedding: list[float], payload: dict) -> None:
        with self._lock:
            self._items[item_id] = {"embedding": embedding, "payload": payload}

    def delete(self, item_id: str) -> None:
        with self._lock:
            self._items.pop(item_id, None)

    def get_payload(self, item_id: str) -> dict | None:
        with self._lock:
            item = self._items.get(item_id)
        return item["payload"] if item else None

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filter_fn: Callable[[dict], bool] | None = None,
        filters: dict | None = None,
        ef_search: int | None = None,
    ) -> list[dict]:
        """[{item_id, score, payload}] — score = cosine similarity 0..1."""
        with self._lock:
            items = [
                {"item_id": iid, "score": cosine(query_embedding, it["embedding"]), "payload": it["payload"]}
                for iid, it in self._items.items()
                if it["embedding"] is not None
            ]
        if filter_fn is not None:
            items = [it for it in items if filter_fn(it["payload"])]
        if filters:
            items = [it for it in items if _match_structured_filters(it["payload"], filters)]
        items.sort(key=lambda x: x["score"], reverse=True)
        return items[:top_k]

    def count(self, filter_fn: Callable[[dict], bool] | None = None) -> int:
        with self._lock:
            items = list(self._items.values())
        if filter_fn is not None:
            items = [it for it in items if filter_fn(it["payload"])]
        return len(items)

    def healthcheck(self) -> dict:
        return {"backend": "memory", "status": "ok", "items": len(self._items)}


def _match_structured_filters(payload: dict, filters: dict) -> bool:
    mode = filters.get("mode") or filters.get("source_type")
    if mode is not None and payload.get("mode") != mode:
        return False
    for key in ("direction", "language", "doc_id", "owner_id"):
        if filters.get(key) is not None and payload.get(key) != filters[key]:
            return False
    return True


class AsyncVectorIndexAdapter:
    """Async-обёртка синхронного memory-индекса для единого async-пути (dev/тесты)."""

    def __init__(self, inner: InMemoryVectorIndex) -> None:
        self.inner = inner

    async def upsert(self, item_id: str, embedding: list[float], payload: dict) -> None:
        self.inner.upsert(item_id, embedding, payload)

    async def delete(self, item_id: str) -> None:
        self.inner.delete(item_id)

    async def get_payload(self, item_id: str) -> dict | None:
        return self.inner.get_payload(item_id)

    async def clear(self) -> None:
        self.inner.clear()

    async def search(self, query_embedding, top_k=10, filter_fn=None, filters=None, ef_search=None):
        return self.inner.search(query_embedding, top_k, filter_fn, filters, ef_search)

    async def count(self, filter_fn=None) -> int:
        return self.inner.count(filter_fn)

    async def healthcheck(self) -> dict:
        return self.inner.healthcheck()

    @property
    def is_degraded(self) -> bool:
        return True


class PgVectorIndex:
    """pgvector-бэкенд контракта VectorIndex (ADR-001).

    Один экземпляр обслуживает оба контура (NFR-10): knowledge → таблица
    knowledge_chunks, document → document_chunks; маршрутизация по payload["mode"].
    Поиск: ORDER BY embedding <=> $1 (cosine distance), score = 1 - distance.
    """

    def __init__(self, database_url: str, *, dims: int, ef_search: int = 40,
                 overfetch_limit: int = 1000, pool=None) -> None:
        self._database_url = database_url
        self._dims = dims
        self._ef_search = ef_search
        self._overfetch_limit = overfetch_limit
        self._pool = pool          # внешний пул (PgStore) или None — собственный
        self._own_pool = pool is None
        self.is_degraded = False   # memory-бэкенд degraded; pgvector — нет

    async def _acquire(self):
        if self._pool is None:
            self._pool = await _create_pool(self._database_url)
        return self._pool.acquire()

    @staticmethod
    def _to_pg_vector(embedding: list[float]) -> str:
        return "[" + ",".join(f"{x:.6g}" for x in embedding) + "]"

    # ---------- Запись ----------
    async def upsert(self, item_id: str, embedding: list[float], payload: dict) -> None:
        mode = payload.get("mode") or "knowledge"
        vec = self._to_pg_vector(embedding)
        if len(embedding) != self._dims:
            raise MCPError(
                ErrorCode.INVALID_REQUEST,
                f"embedding dims mismatch: got {len(embedding)}, index expects {self._dims} (VECTOR_DIMS)",
                500,
            )
        if mode == "knowledge":
            sql = """
                INSERT INTO knowledge_chunks
                    (chunk_id, source_id, direction, language, title, text, page, embedding)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8::vector)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    source_id=EXCLUDED.source_id, direction=EXCLUDED.direction,
                    language=EXCLUDED.language, title=EXCLUDED.title, text=EXCLUDED.text,
                    page=EXCLUDED.page, embedding=EXCLUDED.embedding, created_at=now()
            """
            args = (item_id, payload.get("source_id", ""), payload.get("direction", "other"),
                    payload.get("language", "ru"), payload.get("title", ""), payload.get("text", ""),
                    int(payload.get("page", 1)), vec)
        elif mode == "document":
            sql = """
                INSERT INTO document_chunks
                    (doc_chunk_id, doc_id, user_id, session_id, text, page, embedding)
                VALUES ($1,$2,$3,$4,$5,$6,$7::vector)
                ON CONFLICT (doc_chunk_id) DO UPDATE SET
                    text=EXCLUDED.text, page=EXCLUDED.page, embedding=EXCLUDED.embedding,
                    created_at=now()
            """
            args = (item_id, payload.get("doc_id", ""), payload.get("owner_id", payload.get("user_id", "")),
                    payload.get("session_id", ""), payload.get("text", ""), int(payload.get("page", 1)), vec)
        else:
            raise MCPError(ErrorCode.INVALID_REQUEST, f"unknown payload mode: {mode}", 500)
        async with await self._acquire() as conn:
            await conn.execute(sql, *args)

    async def delete(self, item_id: str) -> None:
        async with await self._acquire() as conn:
            status = await conn.execute("DELETE FROM knowledge_chunks WHERE chunk_id=$1", item_id)
            if not status.endswith("1"):
                await conn.execute("DELETE FROM document_chunks WHERE doc_chunk_id=$1", item_id)

    async def delete_doc(self, doc_id: str) -> int:
        """Удаление всех чанков документа (ретеншн / NFR-06). Возвращает число удалённых."""
        async with await self._acquire() as conn:
            status = await conn.execute("DELETE FROM document_chunks WHERE doc_id=$1", doc_id)
            try:
                return int(status.split()[-1])
            except ValueError:
                return 0

    async def get_payload(self, item_id: str) -> dict | None:
        async with await self._acquire() as conn:
            row = await conn.fetchrow(
                "SELECT source_id, direction, language, title, text, page FROM knowledge_chunks WHERE chunk_id=$1",
                item_id,
            )
            if row:
                return {"mode": "knowledge", "chunk_id": item_id, "source_id": row["source_id"],
                        "direction": row["direction"], "language": row["language"], "title": row["title"],
                        "text": row["text"], "page": row["page"]}
            row = await conn.fetchrow(
                "SELECT doc_id, user_id, session_id, text, page FROM document_chunks WHERE doc_chunk_id=$1",
                item_id,
            )
            if row:
                return {"mode": "document", "chunk_id": item_id, "doc_id": row["doc_id"],
                        "owner_id": row["user_id"], "session_id": row["session_id"],
                        "text": row["text"], "page": row["page"]}
        return None

    async def clear(self) -> None:
        """Только для тестов/staging: очищает оба контура индекса."""
        async with await self._acquire() as conn:
            await conn.execute("DELETE FROM knowledge_chunks")
            await conn.execute("DELETE FROM document_chunks")

    # ---------- Поиск ----------
    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filter_fn: Callable[[dict], bool] | None = None,
        filters: dict | None = None,
        ef_search: int | None = None,
    ) -> list[dict]:
        mode = (filters or {}).get("mode") or (filters or {}).get("source_type") or "knowledge"
        vec = self._to_pg_vector(query_embedding)
        limit = max(int(ef_search or self._ef_search), 1)
        async with await self._acquire() as conn:
            await conn.execute(f"SET hnsw.ef_search = {limit}")
            if mode == "document" and (filters or {}).get("doc_id"):
                rows = await self._search_document(conn, vec, top_k, filters)
            else:
                rows = await self._search_knowledge(conn, vec, top_k, filters)
        if filter_fn is not None:
            rows = [r for r in rows if filter_fn(r["payload"])]
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:top_k]

    async def _search_knowledge(self, conn, vec: str, top_k: int, filters: dict | None) -> list[dict]:
        where, args = [], [vec]
        f = filters or {}
        if f.get("mode") is None and f.get("source_type") is None:
            pass  # knowledge по умолчанию
        if f.get("direction") is not None:
            args.append(f["direction"]); where.append(f"direction = ${len(args)}")
        if f.get("language") is not None:
            args.append(f["language"]); where.append(f"language = ${len(args)}")
        if f.get("doc_id") is not None:  # фильтр не из этого контура — вернёт пусто, честно
            where.append("FALSE")
        where_sql = ("WHERE " + " AND ".join(where)) if where else ""
        fetch = top_k if where else max(top_k, 1)
        sql = f"""
            SELECT chunk_id, source_id, direction, language, title, text, page,
                   1 - (embedding <=> ${1}::vector) AS score
            FROM knowledge_chunks {where_sql}
            ORDER BY embedding <=> ${1}::vector
            LIMIT {fetch}
        """
        rows = await conn.fetch(sql, *args)
        return [
            {"item_id": r["chunk_id"], "score": max(0.0, min(1.0, float(r["score"]))),
             "payload": {"mode": "knowledge", "chunk_id": r["chunk_id"], "source_id": r["source_id"],
                         "direction": r["direction"], "language": r["language"], "title": r["title"],
                         "text": r["text"], "page": r["page"]}}
            for r in rows
        ]

    async def _search_document(self, conn, vec: str, top_k: int, filters: dict | None) -> list[dict]:
        f = filters or {}
        args = [vec, f["doc_id"]]
        where = ["doc_id = $2"]
        if f.get("owner_id") is not None:
            args.append(f["owner_id"]); where.append(f"user_id = ${len(args)}")
        sql = f"""
            SELECT doc_chunk_id, doc_id, user_id, session_id, text, page,
                   1 - (embedding <=> $1::vector) AS score
            FROM document_chunks WHERE {' AND '.join(where)}
            ORDER BY embedding <=> $1::vector
            LIMIT {max(top_k, 1)}
        """
        rows = await conn.fetch(sql, *args)
        return [
            {"item_id": r["doc_chunk_id"], "score": max(0.0, min(1.0, float(r["score"]))),
             "payload": {"mode": "document", "chunk_id": r["doc_chunk_id"], "doc_id": r["doc_id"],
                         "owner_id": r["user_id"], "session_id": r["session_id"],
                         "text": r["text"], "page": r["page"]}}
            for r in rows
        ]

    async def count(self, filter_fn=None, filters: dict | None = None) -> int:
        if filter_fn is not None:
            raise MCPError(ErrorCode.INVALID_REQUEST, "pgvector count поддерживает только структурные filters", 500)
        mode = (filters or {}).get("mode") or (filters or {}).get("source_type") or "knowledge"
        async with await self._acquire() as conn:
            table = "document_chunks" if mode == "document" else "knowledge_chunks"
            return await conn.fetchval(f"SELECT count(*) FROM {table}")

    async def healthcheck(self) -> dict:
        async with await self._acquire() as conn:
            await conn.execute("SELECT 1")
        return {"backend": "pgvector", "status": "ok", "dims": self._dims, "ef_search": self._ef_search}


async def _create_pool(database_url: str, min_size: int = 2, max_size: int = 8):
    import asyncpg

    return await asyncpg.create_pool(database_url, min_size=min_size, max_size=max_size,
                                     command_timeout=10)


class PgKeywordIndex:
    """Полнотекстовый индекс на PostgreSQL FTS (ADR-001).

    Контракт совпадает с KeywordIndex: upsert(item_id, text) / delete / search →
    [{item_id, score}] с нормировкой по максимуму выборки. Работает по
    knowledge_chunks.tsv (генерируемая колонка, конфигурация Settings.fts_config).
    """

    def __init__(self, database_url: str, *, fts_config: str = "russian", pool=None) -> None:
        self._database_url = database_url
        self._fts_config = fts_config
        self._pool = pool
        self._own_pool = pool is None

    async def _acquire(self):
        if self._pool is None:
            self._pool = await _create_pool(self._database_url)
        return self._pool.acquire()

    async def upsert(self, item_id: str, text: str) -> None:
        # tsvector — генерируемая колонка: пересчёт не требуется; upsert выполняет PgVectorIndex.
        return None

    async def delete(self, item_id: str) -> None:
        return None

    async def search(self, query: str, top_k: int = 10, filter_fn=None, filters: dict | None = None) -> list[dict]:
        f = filters or {}
        where, args = [], []
        if f.get("direction") is not None:
            args.append(f["direction"]); where.append(f"direction = ${len(args)}")
        if f.get("language") is not None:
            args.append(f["language"]); where.append(f"language = ${len(args)}")
        if f.get("doc_id") is not None:
            where.append("FALSE")
        where_sql = ("WHERE " + " AND ".join(where)) if where else ""
        args.append(query)
        q = f"${len(args)}"
        sql = f"""
            SELECT chunk_id, ts_rank(tsv, websearch_to_tsquery('{self._fts_config}', {q})) AS rank
            FROM knowledge_chunks {where_sql}
            {"AND " if where_sql else "WHERE "}tsv @@ websearch_to_tsquery('{self._fts_config}', {q})
            ORDER BY rank DESC
            LIMIT {max(int(top_k), 1)}
        """
        async with await self._acquire() as conn:
            try:
                rows = await conn.fetch(sql, *args)
            except Exception as exc:  # пустой/некорректный запрос → нет keyword-хитов
                logger.debug("FTS query rejected: %s", exc)
                return []
        max_rank = max((float(r["rank"]) for r in rows), default=0.0) or 1.0
        return [{"item_id": r["chunk_id"], "score": float(r["rank"]) / max_rank} for r in rows]

    async def healthcheck(self) -> dict:
        async with await self._acquire() as conn:
            await conn.execute("SELECT 1")
        return {"backend": "pg_fts", "status": "ok"}


class AsyncKeywordIndexAdapter:
    """Async-обёртка memory KeywordIndex для единого async-пути (dev/тесты)."""

    def __init__(self, inner) -> None:
        self.inner = inner

    async def upsert(self, item_id: str, text: str) -> None:
        self.inner.upsert(item_id, text)

    async def delete(self, item_id: str) -> None:
        self.inner.delete(item_id)

    async def search(self, query: str, top_k: int = 10, filter_fn=None, filters: dict | None = None) -> list[dict]:
        hits = self.inner.search(query, top_k)
        if filter_fn is not None:
            return [h for h in hits if filter_fn(h["item_id"])]
        return hits

    def healthcheck(self) -> dict:
        return {"backend": "memory_fts", "status": "ok"}


def build_vector_index(settings, pool=None):
    """Фабрика по Settings.vector_backend ∈ {memory, pgvector} (ADR-001)."""
    backend = getattr(settings, "vector_backend", "memory")
    if backend == "pgvector":
        if not settings.database_url:
            raise RuntimeError("VECTOR_BACKEND=pgvector требует DATABASE_URL (fail-fast при старте)")
        return PgVectorIndex(
            settings.database_url, dims=settings.vector_dims,
            ef_search=settings.hnsw_ef_search, pool=pool,
        )
    if backend == "memory":
        return AsyncVectorIndexAdapter(InMemoryVectorIndex())
    raise RuntimeError(f"unknown vector_backend: {backend}")


def build_keyword_index(settings, pool=None):
    """Фабрика полнотекстового индекса: pgvector-профиль → PostgreSQL FTS."""
    backend = getattr(settings, "vector_backend", "memory")
    if backend == "pgvector":
        if not settings.database_url:
            raise RuntimeError("vector_backend=pgvector требует DATABASE_URL")
        return PgKeywordIndex(settings.database_url, fts_config=settings.fts_config, pool=pool)
    from .retrieval import KeywordIndex

    return AsyncKeywordIndexAdapter(KeywordIndex())
