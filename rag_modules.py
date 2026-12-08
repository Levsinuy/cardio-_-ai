"""Knowledge RAG — поиск по утверждённой медицинской базе (ТЗ §4).

- В поиске участвуют только источники со статусом approved (draft/deprecated/archived
  исключаются — AC-07).
- Фильтры: направление, язык, approved.
- Низкая релевантность → found=false: бот сообщает об отсутствии данных (AC-06),
  не выдумывает ответ и не создаёт диагноз.
- Изоляция от Document RAG (NFR-10): этот контур никогда не смешивается с
  чанками пользовательских документов.

Этап A (ADR-001): search() асинхронный; storage — единый async-интерфейс
(memory-адаптер или PgStorage); vector_index — memory/pgvector, keyword —
memory BM25/PostgreSQL FTS. Логика гейтов идентична для обоих бэкендов.
"""

from __future__ import annotations

from core.errors import ErrorCode, MCPError, VALID_DIRECTIONS
from core.models import DocumentStatus
from .embeddings import maybe_await
from .retrieval import content_tokens, effective_relevance_floor


class KnowledgeRAG:
    def __init__(self, storage, retriever, settings) -> None:
        self.storage = storage
        self.retriever = retriever
        self.settings = settings

    def _direction_filter(self, direction: str | None):
        def flt(payload: dict) -> bool:
            if payload.get("mode") != "knowledge":
                return False
            if payload.get("direction") != direction:
                return False
            return True
        return flt

    async def search(self, query: str, direction: str, language: str = "ru", top_k: int | None = None) -> dict:
        if direction not in VALID_DIRECTIONS:
            raise MCPError(ErrorCode.INVALID_DIRECTION, f"Недопустимое направление: {direction}", 400)
        top_k = top_k or self.settings.final_top_k
        top_k = min(top_k, self.settings.final_top_k * 2)  # max 10 по контракту tool

        filters = {"mode": "knowledge", "direction": direction}
        try:
            hits = await self.retriever.search(
                query, top_k=top_k + 4,
                filter_fn=self._direction_filter(direction), filters=filters,
            )
        except MCPError as e:
            if e.code == ErrorCode.SEARCH_TIMEOUT:
                raise
            raise MCPError(ErrorCode.KNOWLEDGE_BASE_UNAVAILABLE, f"База знаний недоступна: {e.message}", 503) from e

        results = []
        for h in hits:
            src = await self.storage.get_knowledge_source(h["payload"]["source_id"])
            if src is None or src.status != "approved":
                # AC-07: deprecated/draft/archived исключены из выдачи
                continue
            # Двойной гейт релевантности: fused-score и абсолютный порог по сырой
            # cosine/keyword — иначе best-hit после min-max всегда «релевантен»
            if h["score"] < self.settings.similarity_threshold:
                continue
            floor = effective_relevance_floor(self.settings, h.get("q_len", 3))
            if max(h.get("raw_vec", 0.0), h.get("raw_kw", 0.0)) < floor:
                continue
            results.append({
                "chunk_id": h["payload"]["chunk_id"],
                "source_id": h["payload"]["source_id"],
                "title": src.title,
                "text": h["payload"]["text"],
                "page": h["payload"]["page"],
                "score": round(h["score"], 4),
                "source_url": src.url,
                "updated_at": src.updated_at,
            })
            if len(results) >= top_k:
                break

        if not results:
            return {"results": [], "found": False, "confidence": 0.0}

        confidence = max(r["score"] for r in results)
        return {"results": results, "found": True, "confidence": round(confidence, 4)}


class DocumentRAG:
    """Изолированный контур ответов по документам пользователя (ТЗ §4 «Отдельный
    Document RAG»): поиск только по doc_id после проверки владельца; в режиме
    ответа по документу Knowledge RAG запрещён.

    Этап A: поиск выполняется через VectorIndex обоих профилей (memory/pgvector)
    со структурными фильтрами doc_id+owner_id; keyword-сигнал считается по тексту
    чанка тем же способом, что и раньше → идемпотентные вердикты AC-09/AC-11.
    """

    def __init__(self, storage, retriever, settings) -> None:
        self.storage = storage
        self.retriever = retriever
        self.settings = settings

    async def search(self, user_id: str, doc_id: str, query: str, top_k: int | None = None) -> dict:
        top_k = top_k or self.settings.final_top_k
        doc = await self.storage.get_document(doc_id)
        if doc is None:
            raise MCPError(ErrorCode.DOCUMENT_NOT_FOUND, f"Документ {doc_id} не найден", 404)
        if doc.user_id != user_id:
            # AC-10: доступ к чужому документу запрещён, текст не передаётся, событие аудируется
            raise MCPError(ErrorCode.DOCUMENT_ACCESS_DENIED, "Документ принадлежит другому пользователю", 403)
        if doc.status != DocumentStatus.PROCESSED:
            raise MCPError(
                ErrorCode.DOCUMENT_NOT_PROCESSED,
                f"Документ в статусе {doc.status}; ответ возможен только для processed",
                409,
            )

        q_emb = await maybe_await(self.retriever.embedder.embed(self.retriever.normalize_query(query)))
        q_tokens = set(content_tokens(query))
        filters = {"mode": "document", "doc_id": doc_id, "owner_id": user_id}

        def doc_filter(payload: dict) -> bool:
            return payload.get("mode") == "document" and payload.get("doc_id") == doc_id

        hits = await self.retriever.vector_index.search(
            q_emb, top_k=max(top_k, 1) * 4, filter_fn=doc_filter, filters=filters
        )
        if not hits:
            return {"doc_id": doc_id, "found": False, "answer_context": [], "citations": []}

        scored = []
        for hit in hits:
            vec = hit["score"]
            payload = hit["payload"]
            kw = 0.0
            if q_tokens:
                ct = set(content_tokens(payload.get("text", "")))
                kw = len(q_tokens & ct) / max(1, len(q_tokens))
            score = 0.6 * vec + 0.4 * kw
            scored.append((payload, score))
        scored.sort(key=lambda x: x[1], reverse=True)

        answer_context = []
        citations = []
        for payload, score in scored[:top_k]:
            # Абсолютный гейт релевантности: fused = 0.6*cosine + 0.4*keyword-overlap
            if score < self.settings.relevance_floor:
                continue
            answer_context.append({
                "chunk_id": payload["chunk_id"],
                "text": payload["text"],
                "page": payload["page"],
                "score": round(score, 4),
            })
            citations.append({"doc_id": doc_id, "page": payload["page"], "chunk_id": payload["chunk_id"]})

        if not answer_context:
            # AC-11: ответа в документе нет — found=false, внешние знания не подмешиваются
            return {"doc_id": doc_id, "found": False, "answer_context": [], "citations": []}
        return {
            "doc_id": doc_id,
            "found": True,
            "answer_context": answer_context,
            "citations": citations,
            "confidence": max(a["score"] for a in answer_context),
        }
