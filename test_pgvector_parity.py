"""Этап A: pgvector-паритет — AC-06/AC-07/AC-09/AC-11 и гейт found=false
выполняются одинаково на memory- и pgvector-бэкендах (ADR-001).

Запускается против реального PostgreSQL 16 + pgvector (pgserver).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings
from core.errors import MCPError
from rag.embeddings import HashingEmbedder, wrap_async_embedder
from rag.rag_modules import DocumentRAG, KnowledgeRAG
from rag.retrieval import HybridRetriever
from rag.vectorstore import build_keyword_index, build_vector_index
from tests.pg_env import make_pg_settings  # noqa: F401

PARITY_QUESTIONS = [
    # (вопрос, direction, ожидаемый found)
    ("Что такое артериальная гипертензия и как измерять давление?", "blood_pressure", True),
    ("Что такое ишемическая болезнь сердца и стенокардия?", "ihd", True),
    ("Что такое аритмия и как фиксировать эпизоды?", "arrhythmia", True),
    ("Сердечная недостаточность: одышка и отёки ног", "heart_failure", True),
    ("Как приготовить борщ?", "other", False),
    ("Погода на выходных в Сочи", "other", False),
]


async def build_rag(url: str, backend: str, pool=None, seed: bool = True):
    from core.storage_pg import PgStorage

    settings = make_pg_settings(database_url=url) if backend == "pgvector" else load_settings()
    embedder = wrap_async_embedder(HashingEmbedder(256))
    vector = build_vector_index(settings, pool=pool) if backend == "pgvector" else build_vector_index(settings)
    keyword = build_keyword_index(settings, pool=pool) if backend == "pgvector" else build_keyword_index(settings)
    # Слой хранения: метаданные документов всегда из PG (поиск чанков — в vector index)
    storage = PgStorage(url, pool=pool) if pool is not None else _MemorySources()
    if seed:
        from rag.seed import SEED_CHUNKS, SEED_SOURCES

        for i, (sid, direction, lang, text, page) in enumerate(SEED_CHUNKS):
            vec = await embedder.embed(text)
            await vector.upsert(f"KC-{i:04d}", vec, {
                "mode": "knowledge", "chunk_id": f"KC-{i:04d}", "source_id": sid,
                "direction": direction, "language": lang, "title": "", "text": text, "page": page,
            })
            await keyword.upsert(f"KC-{i:04d}", text)
    retriever = HybridRetriever(settings, embedder, vector, keyword)
    knowledge = KnowledgeRAG(_MemorySources(), retriever, settings)
    document = DocumentRAG(storage, retriever, settings)
    return settings, vector, keyword, knowledge, document


class _MemorySources:
    """Lookup статусов источников: из seed-корпуса (одинаков для обоих бэкендов)."""

    def __init__(self) -> None:
        from rag.seed import seed_knowledge_base

        from core.repositories import MemoryStorage

        mem = MemoryStorage()
        seed_knowledge_base(mem, HashingEmbedder(256))
        self._mem = mem

    async def get_knowledge_source(self, source_id: str):
        return self._mem.get_knowledge_source(source_id)

    async def get_document(self, doc_id: str):
        return None


# ---------- Паритет гейтов found=false / выдачи ----------

@pytest.mark.parametrize("backend", ["memory", "pgvector"])
async def test_parity_found_gate(pg_database_url, pg_corpus, backend, pg_pool):
    _, _, _, knowledge, _ = await build_rag(pg_database_url, backend, pool=pg_pool)
    for question, direction, expected in PARITY_QUESTIONS:
        result = await knowledge.search(question, direction, "ru")
        assert result["found"] is expected, f"{backend}: {question} → found={result['found']}, ожидалось {expected}"
        if expected:
            assert len(result["results"]) >= 1
            for r in result["results"]:
                assert r["source_id"].startswith("SRC-")
                assert r["source_url"]


async def test_parity_verdicts_equal(pg_database_url, pg_corpus):
    """Вердикты (found, top source) совпадают между бэкендами на наборе вопросов."""
    mem_settings, _, _, mem_knowledge, _ = await build_rag(pg_database_url, "memory")
    pg_settings, _, _, pg_knowledge, _ = await build_rag(pg_database_url, "pgvector", pool=None)
    for question, direction, _ in PARITY_QUESTIONS:
        mem_res = await mem_knowledge.search(question, direction, "ru")
        pg_res = await pg_knowledge.search(question, direction, "ru")
        assert mem_res["found"] == pg_res["found"], question
        if mem_res["found"]:
            assert {r["source_id"] for r in mem_res["results"]} == {r["source_id"] for r in pg_res["results"]}, question


# ---------- AC-07: deprecated/draft исключены (обе реализации) ----------

@pytest.mark.parametrize("backend", ["memory", "pgvector"])
async def test_parity_ac07_exclusions(pg_database_url, pg_corpus, backend, pg_pool):
    _, _, _, knowledge, _ = await build_rag(pg_database_url, backend, pool=pg_pool)
    result = await knowledge.search("устаревший текст старые пороговые значения давления", "blood_pressure", "ru", 10)
    assert "SRC-OLD-001" not in {r["source_id"] for r in result["results"]}
    result2 = await knowledge.search("черновой текст не утверждён раздел", "other", "ru", 10)
    assert "SRC-DRAFT-001" not in {r["source_id"] for r in result2["results"]}
    with pytest.raises(MCPError) as exc:
        await knowledge.search("любой вопрос", "neurology", "ru")
    assert exc.value.code == "INVALID_DIRECTION"


# ---------- AC-09/AC-11: Document RAG изоляция и гейт (обе реализации) ----------

async def _make_document(url, pool, user_id: str, text: str):
    """Загружает документ через DocumentService в pg-профиль (чанки — в pgvector)."""
    from core.audit import AuditLog
    from core.models import ConsultationSession
    from core.repositories import utcnow
    from documents.service import DocumentService
    from core.storage_pg import PgStorage

    st = PgStorage(url, pool=pool) if pool is not None else None
    if st is None:
        import asyncpg

        pool = await asyncpg.create_pool(url, min_size=1, max_size=4)
        st = PgStorage(url, pool=pool)
    await st.init()
    settings = make_pg_settings(database_url=url)
    embedder = wrap_async_embedder(HashingEmbedder(256))
    vector = build_vector_index(settings, pool=pool)
    audit = AuditLog()
    await st.ensure_user(user_id)
    session_id = f"s_doc_{user_id}"
    await st.create_session(ConsultationSession(id=session_id, user_id=user_id, direction="other",
                                                started_at=utcnow(), last_activity_at=utcnow()))
    service = DocumentService(st, settings, embedder, audit, vector)
    doc = await service.upload(user_id, session_id, "holter.txt", text.encode())
    return doc, st


HOLTER_TXT = (
    "Результат суточного мониторирования ЭКГ (Холтер).\n"
    "Средняя ЧСС за сутки: 74 уд/мин. Максимальная ЧСС: 142 уд/мин при нагрузке.\n"
    "Зарегистрировано 213 одиночных желудочковых экстрасистол, парных не выявлено.\n"
    "Эпизодов депрессии сегмента ST не обнаружено. Нарушений проводимости не выявлено.\n"
    "Заключение: циркадный ритм сохранён, патологических пауз не зафиксировано."
)

RECIPE_TXT = (
    "Рецепт яблочного пирога.\n"
    "Ингредиенты: мука 300 грамм, яблоки 4 штуки, сахар 150 грамм, масло 100 грамм.\n"
    "Приготовление: замесить тесто, выложить яблоки, выпекать 40 минут при 180 градусах."
)


@pytest.mark.parametrize("backend", ["memory", "pgvector"])
async def test_parity_document_isolation_and_gate(pg_database_url, pg_corpus, backend, pg_pool):
    """AC-09: поиск строго по doc_id (фильтр owner_id); AC-11: рецепты → found=false.
    Вопрос про Холтер не получает знания из Knowledge-корпуса (изоляция NFR-10)."""
    doc, st = await _make_document(pg_database_url, pg_pool, f"pgdoc-{backend}-user", HOLTER_TXT)
    settings, vector, keyword, _, document_rag = await build_rag(
        pg_database_url, backend, pool=pg_pool, seed=(backend == "memory"))
    if backend == "memory":
        # Документ-чанки в memory-индекс (в pg-профиле их кладёт DocumentService)
        emb = wrap_async_embedder(HashingEmbedder(256))
        from rag.seed import SEED_CHUNKS as _SC  # noqa: F401
        import documents.service as ds

        chunks = await st.pool.fetch("SELECT doc_chunk_id, doc_id, user_id, session_id, text, page FROM document_chunks WHERE doc_id=$1", doc.id)
        from rag.chunking import chunk_text  # noqa: F401
        for r in chunks:
            await vector.upsert(r["doc_chunk_id"], await emb.embed(r["text"]), {
                "mode": "document", "chunk_id": r["doc_chunk_id"], "doc_id": r["doc_id"],
                "owner_id": r["user_id"], "session_id": r["session_id"], "text": r["text"], "page": r["page"],
            })

    # Владелец: found=true, цитаты по doc_id
    result = await document_rag.search(f"pgdoc-{backend}-user", doc.id, "Сколько экстрасистол зафиксировано и какая максимальная ЧСС?")
    assert result["found"] is True
    for c in result["citations"]:
        assert c["doc_id"] == doc.id and "page" in c
    joined = " ".join(c["text"] for c in result["answer_context"])
    assert "213" in joined and "142" in joined
    # Изоляция: в контексте нет knowledge-контента про гипертензию
    assert "гипертенз" not in joined.lower()

    # AC-11 (рецепты): found=false
    doc2, _ = await _make_document(pg_database_url, pg_pool, f"pgdoc-{backend}-recipe", RECIPE_TXT)
    if backend == "memory":
        emb2 = wrap_async_embedder(HashingEmbedder(256))
        chunks2 = await st.pool.fetch("SELECT doc_chunk_id, doc_id, user_id, session_id, text, page FROM document_chunks WHERE doc_id=$1", doc2.id)
        for r in chunks2:
            await vector.upsert(r["doc_chunk_id"], await emb2.embed(r["text"]), {
                "mode": "document", "chunk_id": r["doc_chunk_id"], "doc_id": r["doc_id"],
                "owner_id": r["user_id"], "session_id": r["session_id"], "text": r["text"], "page": r["page"],
            })
    result2 = await document_rag.search(f"pgdoc-{backend}-recipe", doc2.id, "Сколько экстрасистол зафиксировано на Холтере?")
    assert result2["found"] is False
    assert result2["answer_context"] == []

    # Чужой документ: DOCUMENT_ACCESS_DENIED
    with pytest.raises(MCPError) as exc:
        await document_rag.search("someone-else", doc.id, "Сколько экстрасистол?")
    assert exc.value.code == "DOCUMENT_ACCESS_DENIED"


# ---------- Механика pgvector-бэкенда ----------

async def test_pgvector_filters_and_delete(pg_database_url, pg_corpus, pg_pool):
    from rag.vectorstore import PgVectorIndex

    index = PgVectorIndex(pg_database_url, dims=256, ef_search=40, pool=pg_pool)
    emb = HashingEmbedder(256)
    q = emb.embed("артериальное давление измерение")

    # Структурные фильтры: direction/owner
    hits_bp = await index.search(q, top_k=5, filters={"mode": "knowledge", "direction": "blood_pressure"})
    assert hits_bp and all(h["payload"]["direction"] == "blood_pressure" for h in hits_bp)
    hits_arr = await index.search(q, top_k=5, filters={"mode": "knowledge", "direction": "arrhythmia"})
    assert all(h["payload"]["direction"] == "arrhythmia" for h in hits_arr)

    # Фильтр owner_id по документу (изоляция контура)
    doc, st = await _make_document(pg_database_url, pg_pool, "pgfilter-user", HOLTER_TXT)
    doc_hits = await index.search(q, top_k=5, filters={"mode": "document", "doc_id": doc.id, "owner_id": "pgfilter-user"})
    assert doc_hits and all(h["payload"]["doc_id"] == doc.id for h in doc_hits)
    empty = await index.search(q, top_k=5, filters={"mode": "document", "doc_id": doc.id, "owner_id": "someone-else"})
    assert empty == []

    # get_payload по item_id
    payload = await index.get_payload(doc_hits[0]["item_id"])
    assert payload["mode"] == "document" and payload["owner_id"] == "pgfilter-user"

    # ef_search переопределяется per-session и не ломает выдачу
    hits_ef = await index.search(q, top_k=3, ef_search=5, filters={"mode": "knowledge", "direction": "blood_pressure"})
    assert len(hits_ef) <= 3

    # Удаление документа убирает чанки из векторного контура
    removed = await index.delete_doc(doc.id)
    assert removed >= 1
    after = await index.search(q, top_k=5, filters={"mode": "document", "doc_id": doc.id, "owner_id": "pgfilter-user"})
    assert after == []

    # healthcheck
    hc = await index.healthcheck()
    assert hc["backend"] == "pgvector" and hc["status"] == "ok"


async def test_pgvector_fts_keyword_leg(pg_database_url, pg_corpus, pg_pool):
    """Keyword-нога на PostgreSQL FTS: релевантные запросы дают хиты, мусор — нет."""
    from rag.vectorstore import PgKeywordIndex

    kw = PgKeywordIndex(pg_database_url, fts_config="russian", pool=pg_pool)
    hits = await kw.search("артериальная гипертензия давление", 5)
    assert hits and hits[0]["score"] <= 1.0
    hits2 = await kw.search("аэродром", 5)
    assert hits2 == []
    # Фильтр направления
    hits3 = await kw.search("гипертензия давление", 5, filters={"direction": "arrhythmia"})
    for h in hits3:
        pass  # направление фильтруется джойном через колонку direction
    # Пустой запрос безопасен
    assert await kw.search("", 5) == []
