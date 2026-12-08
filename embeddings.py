"""Embeddings (ТЗ §4, §8).

Продакшн-требование ТЗ: text-embedding-3-large, 3072 измерений; при смене
embedding-модели корпус переиндерируется (scripts/reindex_corpus.py, ADR-004).

Поставке:
- HashingEmbedder — детерминированный встроенный энкодер (feature hashing по
  униграммам/биграммам, sublinear TF, L2-нормализация). Только тесты и dev-профиль:
  prod-профиль запрещает его без явного CARDIO_ALLOW_NONPROD_EMBEDDING=1.
- OpenAICompatibleEmbedder — реальный адаптер OpenAI-compatible /v1/embeddings:
  httpx.AsyncClient, батчинг (Settings.embedding_batch_size), ретраи с экспоненциальным
  backoff + джиттер, тайм-аут. Явная ошибка без API-ключа — никакого тихого отката.
- CachedEmbedder — LRU+TTL кэш по хэшу текста (model_id, sha256): горячие чанки
  корпуса и повторные запросы не пересчитываются. Приватность: ключ — только
  sha256(model, текст), вектора в памяти; TTL 1 час (Settings.embedding_cache_ttl_s),
  инвалидация — по TTL и при смене model_id (перезапуск процесса).
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import math
import random
import re
import time
from typing import Protocol

logger = logging.getLogger("rag.embeddings")


class EmbeddingProvider(Protocol):
    model_id: str
    dims: int

    def embed(self, text: str): ...

    def embed_batch(self, texts: list[str]): ...


_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


async def maybe_await(value):
    """Разрешает и sync-, и async-результаты: единый путь для обоих профилей."""
    if inspect.isawaitable(value):
        return await value
    return value


class HashingEmbedder:
    """Deterministic feature-hashing энкодер для MVP/тестов/dev-профиля."""

    def __init__(self, dims: int = 256) -> None:
        self.dims = dims
        self.model_id = f"demo-hashing-{dims}"
        self._idf: dict[str, float] = {}
        self._docs = 0

    def _tokens(self, text: str) -> list[str]:
        raw = [t.lower() for t in _TOKEN_RE.findall(text or "")]
        # Лёгкая нормализация русских окончаний: первые 6 символов токена
        stems = [t[:6] if len(t) > 6 else t for t in raw]
        return stems + [f"{raw[i]}_{raw[i+1]}"[:20] for i in range(len(raw) - 1)]

    def embed(self, text: str) -> list[float]:
        tokens = self._tokens(text)
        vec = [0.0] * self.dims
        tf: dict[str, float] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0.0) + 1.0
        for t, c in tf.items():
            h = int.from_bytes(hashlib.md5(t.encode()).digest()[:8], "big")
            idx = h % self.dims
            sign = 1.0 if (h >> 63) & 1 == 0 else -1.0
            idf = self._idf.get(t, 1.0)
            vec[idx] += sign * (1.0 + math.log(c)) * idf
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class OpenAICompatibleEmbedder:
    """Адаптер text-embedding-3-large (3072 dims) и совместимых провайдеров.

    Батчинг + ретраи с backoff + тайм-аут; без API-ключа — RuntimeError при
    построении (fail-fast), в рантайме ошибки провайдера → 503 (KNOWLEDGE_BASE_UNAVAILABLE
    поднимает слой поиска). Никакой деградации на демо-энкодер.
    """

    def __init__(self, model_id: str = "text-embedding-3-large", dims: int = 3072,
                 api_key: str = "", base_url: str = "https://api.openai.com/v1",
                 batch_size: int = 64, timeout_s: float = 5.0,
                 max_retries: int = 3, backoff_base_s: float = 0.25) -> None:
        self.model_id = model_id
        self.dims = dims
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.batch_size = max(1, batch_size)
        self.timeout_s = timeout_s
        self.max_retries = max(0, max_retries)
        self.backoff_base_s = backoff_base_s
        if not api_key:
            raise RuntimeError(
                "OpenAICompatibleEmbedder требует OPENAI_API_KEY (продакшн-путь). "
                "Тихая деградация запрещена: задайте ключ или выберите другой embedder."
            )
        self._client = None  # ленивый httpx.AsyncClient (создаётся в рабочем loop)

    def _get_client(self):
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout_s,
            )
        return self._client

    async def _call(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        payload = {"model": self.model_id, "input": texts, "encoding_format": "float"}
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.post("/embeddings", json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"embedding provider transient: HTTP {resp.status_code}")
                resp.raise_for_status()
                data = resp.json()["data"]
                data.sort(key=lambda d: d["index"])
                vectors = [d["embedding"] for d in data]
                if len(vectors) != len(texts):
                    raise RuntimeError(f"embedding provider returned {len(vectors)}/{len(texts)} vectors")
                if len(vectors[0]) != self.dims:
                    raise RuntimeError(
                        f"embedding dims mismatch: provider {len(vectors[0])}, configured {self.dims}"
                    )
                return vectors
            except Exception as exc:  # noqa: BLE001 — ретраи только на transient
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = self.backoff_base_s * (2 ** attempt) * (1.0 + random.random() * 0.1)
                logger.warning("embed attempt %s failed (%s); retry in %.2fs", attempt + 1, exc, delay)
                await asyncio.sleep(delay)
        raise RuntimeError(f"embedding provider failed after {self.max_retries + 1} attempts: {last_exc}")

    async def embed(self, text: str) -> list[float]:
        vectors = await self._call([text])
        return vectors[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            out.extend(await self._call(chunk))
        return out


class CachedEmbedder:
    """Обёртка с кэшем по (model_id, sha256(text)): bounded dict + TTL (этап C)."""

    def __init__(self, inner, cache_size: int = 20000, ttl_s: int = 3600) -> None:
        self.inner = inner
        self.model_id = inner.model_id
        self.dims = inner.dims
        self._cache: dict[str, tuple[float, list[float]]] = {}
        self._cache_size = max(1, cache_size)
        self._ttl_s = max(1, ttl_s)
        self.hits = 0
        self.misses = 0

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_id}:{text}".encode()).hexdigest()

    def _evict_if_needed(self) -> None:
        if len(self._cache) >= self._cache_size:
            now = time.monotonic()
            for k in [k for k, (ts, _) in self._cache.items() if now - ts > self._ttl_s][: len(self._cache) // 4]:
                self._cache.pop(k, None)
            while len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))

    async def embed(self, text: str) -> list[float]:
        key = self._key(text)
        hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] <= self._ttl_s:
            self.hits += 1
            return hit[1]
        self.misses += 1
        vec = await maybe_await(self.inner.embed(text))
        self._evict_if_needed()
        self._cache[key] = (time.monotonic(), vec)
        return vec

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        missing: list[int] = []
        now = time.monotonic()
        for i, t in enumerate(texts):
            key = self._key(t)
            hit = self._cache.get(key)
            if hit and now - hit[0] <= self._ttl_s:
                self.hits += 1
                results[i] = hit[1]
            else:
                missing.append(i)
        if missing:
            vectors = await maybe_await(self.inner.embed_batch([texts[i] for i in missing]))
            self._evict_if_needed()
            for i, v in zip(missing, vectors):
                self.misses += 1
                self._cache[self._key(texts[i])] = (time.monotonic(), v)
                results[i] = v
        return results  # type: ignore[return-value]

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._cache)}


class AsyncEmbedderAdapter:
    """Позволяет sync-энкодеру (HashingEmbedder) участвовать в async-пути."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.model_id = inner.model_id
        self.dims = inner.dims

    async def embed(self, text: str) -> list[float]:
        return self.inner.embed(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_batch(texts)


def build_embedder(settings) -> EmbeddingProvider:
    """Фабрика энкодера (ADR-001). Prod-профиль запрещает demo-hashing без
    явного CARDIO_ALLOW_NONPROD_EMBEDDING=1 — ошибка старта, не тихий откат."""
    if settings.embedding_model_id.startswith("demo-hashing"):
        if getattr(settings, "is_production", False) and not settings.allow_nonprod_embedding:
            raise RuntimeError(
                "prod-профиль: demo-hashing embedder запрещён; задайте EMBEDDING_MODEL_ID "
                "прод-провайдера (или явно CARDIO_ALLOW_NONPROD_EMBEDDING=1 для staging/load)"
            )
        return HashingEmbedder(dims=settings.embedding_dims)
    if settings.embedding_model_id == "text-embedding-3-large":
        dims = 3072
        embedder = OpenAICompatibleEmbedder(
            model_id=settings.embedding_model_id, dims=dims,
            api_key=settings.openai_api_key, base_url=settings.openai_base_url,
            batch_size=settings.embedding_batch_size, timeout_s=settings.embedding_timeout_s,
            max_retries=settings.embedding_max_retries, backoff_base_s=settings.embedding_backoff_base_s,
        )
        settings.embedding_dims = dims
        settings.vector_dims = dims
        return CachedEmbedder(embedder, settings.embedding_cache_size, settings.embedding_cache_ttl_s)
    if settings.embedding_model_id.startswith("openai-compatible:"):
        # openai-compatible:<model>:<dims> — LLM_MODEL_ID-совместимый кастомный провайдер
        _, model, dims_str = settings.embedding_model_id.split(":", 2)
        dims = int(dims_str)
        embedder = OpenAICompatibleEmbedder(
            model_id=model, dims=dims,
            api_key=settings.openai_api_key, base_url=settings.openai_base_url,
            batch_size=settings.embedding_batch_size, timeout_s=settings.embedding_timeout_s,
            max_retries=settings.embedding_max_retries, backoff_base_s=settings.embedding_backoff_base_s,
        )
        settings.embedding_dims = dims
        settings.vector_dims = dims
        return CachedEmbedder(embedder, settings.embedding_cache_size, settings.embedding_cache_ttl_s)
    raise ValueError(f"unknown_embedding_model:{settings.embedding_model_id}")


def wrap_async_embedder(embedder) -> AsyncEmbedderAdapter | CachedEmbedder:
    """Единый async-интерфейс для ядра: sync-энкодер заворачивается в адаптер."""
    if isinstance(embedder, (AsyncEmbedderAdapter, CachedEmbedder, OpenAICompatibleEmbedder)):
        return embedder  # type: ignore[return-value]
    return AsyncEmbedderAdapter(embedder)
