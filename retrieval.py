"""Гибридный поиск и reranking (ТЗ §4 «Векторная БД и стратегия»).

Стратегия из ТЗ:
1. нормализовать запрос и определить направление;
2. сформировать embedding;
3. выполнить векторный и полнотекстовый поиск (Vector Top-K = 10, Keyword Top-K = 10);
4. объединить результаты, убрать дубликаты, выполнить reranking;
5. проверить актуальность и статус источников (только approved);
6. передать LLM контекст с метаданными и цитатами.

Этап A (ADR-001): search() асинхронный и работает с обоими бэкендами через
единый async-интерфейс (memory-адаптеры или PgVectorIndex/PgKeywordIndex).
Оценки и двойной гейт релевантности не изменены: fused = 0.6*vec + 0.4*kw
(min-max нормировка внутри пула), абсолютный гейт — raw cosine / keyword-overlap.
Гейт применялся только к vector-хитам; теперь фильтр direction/mode применяется
и к keyword-хитам после резолва payload (исправление утечки cross-direction,
не меняющее поведение валидных сценариев).
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict

from core.errors import ErrorCode, MCPError


def tokenize(text: str) -> list[str]:
    raw = re.findall(r"[a-zа-яё0-9]+", (text or "").lower())
    return [t[:6] if len(t) > 6 else t for t in raw]


# Стоп-слова исключаются из абсолютного keyword-гейта (они есть почти в каждом чанке)
STOPWORDS = {
    "и", "в", "во", "на", "с", "со", "по", "от", "до", "за", "для", "при", "у", "к", "о", "об",
    "как", "что", "это", "эти", "тот", "так", "же", "ли", "а", "но", "не", "ни", "или", "из",
    "какой", "какая", "какие", "каких", "каком", "кто", "почему", "когда", "где", "сколько",
    "я", "ты", "он", "она", "мы", "вы", "они", "мой", "моя", "моё", "моем", "меня", "мне",
    "the", "a", "an", "of", "to", "in", "on", "for", "what", "is", "are", "and", "or", "my",
}


def content_tokens(text: str) -> set[str]:
    """Значимые токены (без стоп-слов) для абсолютного гейта релевантности."""
    return {t for t in tokenize(text) if t not in STOPWORDS}


def effective_relevance_floor(settings, query_token_count: int) -> float:
    """Абсолютный порог по cosine: для коротких запросов (≤2 значимых токена)
    hash-шум выше, поэтому порог строже — надёжный сигнал для них даёт keyword."""
    floor = settings.relevance_floor
    if query_token_count <= 2:
        floor = max(floor, 0.25)
    return floor


class KeywordIndex:
    """Полнотекстовый индекс (прототип PostgreSQL Full Text Search)."""

    def __init__(self) -> None:
        self._docs: dict[str, list[str]] = {}
        self._df: Counter = Counter()

    def upsert(self, item_id: str, text: str) -> None:
        old = self._docs.get(item_id)
        if old is not None:
            for t in set(old):
                self._df[t] -= 1
                if self._df[t] <= 0:
                    del self._df[t]
        toks = set(tokenize(text))
        self._docs[item_id] = list(toks)
        for t in toks:
            self._df[t] += 1

    def delete(self, item_id: str) -> None:
        old = self._docs.pop(item_id, None)
        if old:
            for t in set(old):
                self._df[t] -= 1
                if self._df[t] <= 0:
                    del self._df[t]

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        q = Counter(tokenize(query))
        if not q or not self._docs:
            return []
        n_docs = len(self._docs)
        scores: dict[str, float] = defaultdict(float)
        for item_id, doc_toks in self._docs.items():
            tf = Counter(doc_toks)
            for t, qc in q.items():
                if t in tf:
                    idf = math.log(1 + n_docs / (1 + self._df.get(t, 0)))
                    scores[item_id] += (1.0 + math.log(tf[t])) * qc * idf
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        max_s = ranked[0][1] or 1.0
        return [{"item_id": iid, "score": s / max_s} for iid, s in ranked]


class HybridRetriever:
    def __init__(self, settings, embedder, vector_index, keyword_index) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vector_index = vector_index
        self.keyword_index = keyword_index
        self.vector_weight = 0.6
        self.keyword_weight = 0.4

    def normalize_query(self, query: str) -> str:
        return re.sub(r"\s+", " ", (query or "")).strip().lower()

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        filter_fn=None,
        filters: dict | None = None,
        timeout_seconds: float | None = None,
    ) -> list[dict]:
        """[{item_id, score, payload, raw_vec, raw_kw, q_len}] по fused-score;
        превышение бюджета — SEARCH_TIMEOUT (fail-closed)."""
        from .embeddings import maybe_await

        top_k = top_k or self.settings.final_top_k
        deadline = time.monotonic() + (timeout_seconds or self.settings.search_timeout_seconds)
        try:
            q = self.normalize_query(query)
            if not q:
                return []
            q_emb = await maybe_await(self.embedder.embed(q))
            vec_hits = await self.vector_index.search(
                q_emb, self.settings.vector_top_k, filter_fn, filters
            )
            self._check_deadline(deadline)
            kw_hits = await self.keyword_index.search(q, self.settings.keyword_top_k)
            self._check_deadline(deadline)

            q_tokens = content_tokens(q)
            # Объединение и дедупликация по item_id
            pool: dict[str, dict] = {}
            for hit in vec_hits:
                pool[hit["item_id"]] = {"item_id": hit["item_id"], "payload": hit["payload"], "vec": hit["score"], "kw": 0.0}
            for hit in kw_hits:
                if hit["item_id"] in pool:
                    pool[hit["item_id"]]["kw"] = hit["score"]
                else:
                    payload = await self.vector_index.get_payload(hit["item_id"])
                    if payload is None:
                        continue  # keyword-only хит без векторного двойника не индексируется
                    pool[hit["item_id"]] = {"item_id": hit["item_id"], "payload": payload, "vec": 0.0, "kw": hit["score"]}
            if not pool:
                return []

            # Фильтр контура/направления применяется и к keyword-хитам (после
            # резолва payload) — поведение совпадает с фильтром vector-хитов
            if filter_fn is not None:
                pool = {k: p for k, p in pool.items() if filter_fn(p["payload"])}
            if filters:
                pool = {k: p for k, p in pool.items() if _match_filters(p["payload"], filters)}
            if not pool:
                return []

            # Абсолютный keyword-сигнал для гейта релевантности: доля токенов
            # запроса, найденных в чанке (нормированный score от KeywordIndex
            # всегда =1.0 у лидера и не годится для порога)
            for p in pool.values():
                doc_tokens = content_tokens(p["payload"].get("text", ""))
                p["raw_kw"] = len(q_tokens & doc_tokens) / max(1, len(q_tokens))

            # Reranking: min-max нормализация обоих сигналов внутри пула, затем
            # взвешенное слияние (в проде — cross-encoder reranker, контракт тот же)
            max_vec = max(p["vec"] for p in pool.values()) or 1.0
            max_kw = max(p["kw"] for p in pool.values()) or 1.0
            for p in pool.values():
                nv = p["vec"] / max_vec
                nk = p["kw"] / max_kw
                p["score"] = self.vector_weight * nv + self.keyword_weight * nk
            ranked = sorted(pool.values(), key=lambda p: p["score"], reverse=True)
            # raw_vec/raw_kw — абсолютные значения для гейта релевантности
            return [
                {"item_id": p["item_id"], "payload": p["payload"], "score": p["score"],
                 "raw_vec": p["vec"], "raw_kw": p["raw_kw"], "q_len": len(q_tokens)}
                for p in ranked[:top_k]
            ]
        except MCPError:
            raise
        except Exception as exc:
            raise MCPError(ErrorCode.KNOWLEDGE_BASE_UNAVAILABLE, f"Ошибка поиска: {exc}", 503) from exc

    def _check_deadline(self, deadline: float) -> None:
        if time.monotonic() > deadline:
            raise MCPError(ErrorCode.SEARCH_TIMEOUT, "Превышено время RAG-поиска", 503)


def _match_filters(payload: dict, filters: dict) -> bool:
    mode = filters.get("mode") or filters.get("source_type")
    if mode is not None and payload.get("mode") != mode:
        return False
    for key in ("direction", "language", "doc_id", "owner_id"):
        if filters.get(key) is not None and payload.get(key) != filters[key]:
            return False
    return True
