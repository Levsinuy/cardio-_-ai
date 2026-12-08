"""Контейнер сервисов: собирает все компоненты и регистрирует MCP tools.

Профили (ADR-001..005):
- dev/test (по умолчанию): MemoryStorage + InMemoryVectorIndex — совместим с
  25 прежними тестами (синхронный фасад container.limits через SyncServiceBridge).
- postgres/pgvector (prod/staging/load): PgStorage (async) + PgVectorIndex +
  PgKeywordIndex(FTS); файлы — DiskFileStaging; аудит — PgAuditLog (batch);
  retrieval-логи — в PostgreSQL. Проверка validate_profile(): prod-профиль с
  memory-бэкендами НЕ запускается (fail-fast, без тихих откатов).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from core.audit import AnalyticsSink, AuditLog, PgAuditLog, RagRetrievalLogSink
from core.backpressure import Gate
from core.cta import CTARules
from core.limits import LimitService
from core.models import KnowledgeChunk
from core.repositories import MemoryStorage
from core.safety import EmergencyClassifier
from core.storage_async import AsyncMemoryStorageAdapter
from core.storage_pg import PgStorage
from core.sync_bridge import SyncServiceBridge, BackgroundLoop
from documents.service import DiskFileStaging, DocumentService, InMemoryFileStaging
from mcp_server.registry import ServiceContext, ToolRegistry
from mcp_server.tools import register_all
from rag.embeddings import build_embedder, wrap_async_embedder
from rag.rag_modules import DocumentRAG, KnowledgeRAG
from rag.retrieval import HybridRetriever
from rag.seed import seed_knowledge_base
from rag.vectorstore import build_keyword_index, build_vector_index
from .config import Settings, load_settings
from .llm.client import LLMClient
from .orchestration.orchestrator import Orchestrator

logger = logging.getLogger("app")


@dataclass
class AppContainer:
    settings: Settings
    storage: object                    # MemoryStorage (dev) или PgStorage (prod)
    storage_async: object              # единый async-интерфейс для ядра
    audit: object
    analytics: AnalyticsSink
    limits_service: LimitService       # async-сервис (routes, ctx)
    limits: object                     # dev: sync-мост для тестов; prod: async-сервис
    safety: EmergencyClassifier
    cta_rules: CTARules
    knowledge_rag: KnowledgeRAG
    document_rag: DocumentRAG
    document_service: DocumentService
    registry: ToolRegistry
    ctx: ServiceContext
    orchestrator: Orchestrator
    llm: LLMClient
    vector_index: object
    keyword_index: object
    embedder: object
    db: PgStorage | None
    jobs: list
    sync_loop: BackgroundLoop | None
    rate_limiters: dict
    profile_degradations: list


def _common_components(settings: Settings, storage_async, embedder_async, vector_index,
                       keyword_index, audit, analytics):
    limits = LimitService(storage_async, settings)
    safety = EmergencyClassifier(emergency_numbers=settings.emergency_numbers)
    cta_rules = CTARules(settings, analytics)
    document_service = DocumentService(storage_async, settings, embedder_async, audit, vector_index)
    retriever = HybridRetriever(settings, embedder_async, vector_index, keyword_index)
    knowledge_rag = KnowledgeRAG(storage_async, retriever, settings)
    document_rag = DocumentRAG(storage_async, retriever, settings)
    return limits, safety, cta_rules, document_service, knowledge_rag, document_rag


def build_container(seed: bool = True, settings: Settings | None = None) -> AppContainer:
    """Dev/test-профиль (in-memory). Контракты и поведение совместимы с baseline."""
    settings = settings or load_settings()
    violations = settings.validate_profile()
    if violations:
        raise RuntimeError("Отказ старта (fail-fast): " + "; ".join(violations))

    mem = MemoryStorage()
    storage_async = AsyncMemoryStorageAdapter(mem)
    audit = AuditLog()
    analytics = AnalyticsSink()

    embedder_sync = build_embedder(settings)
    embedder = wrap_async_embedder(embedder_sync)
    vector_index = build_vector_index(settings)
    keyword_index = build_keyword_index(settings)

    limits_service, safety, cta_rules, document_service, knowledge_rag, document_rag = \
        _common_components(settings, storage_async, embedder, vector_index, keyword_index, audit, analytics)

    registry = ToolRegistry()
    ctx = ServiceContext(
        settings=settings, storage=storage_async, audit=audit, analytics=analytics,
        limits=limits_service, safety=safety, cta_rules=cta_rules,
        knowledge_rag=knowledge_rag, document_rag=document_rag,
        document_service=document_service,
        rag_retrieval_logs=RagRetrievalLogSink(storage=None),
        file_staging=InMemoryFileStaging(),
    )
    register_all(registry)

    llm = LLMClient(settings)
    rag_gate = Gate("rag", settings.rag_gate_size, settings.rag_gate_wait_s)
    llm_gate = Gate("llm", settings.llm_gate_size, settings.llm_gate_wait_s)
    orchestrator = Orchestrator(settings, storage_async, registry, ctx, llm, audit, rag_gate, llm_gate)

    degradations: list[str] = []
    if settings.using_memory_vector_backend:
        degradations.append("vector_backend=memory (non-production)")
    if settings.using_memory_storage:
        degradations.append("storage_backend=memory (non-production)")
    if settings.embedding_model_id.startswith("demo-hashing"):
        degradations.append("embedding=demo-hashing (non-production)")
    if settings.auth_mode != "oidc":
        degradations.append("auth=dev_header (non-production)")

    if seed:
        seed_knowledge_base(mem, embedder_sync)
        # Индексы Knowledge RAG: только approved-источники (dev — sync-путь)
        for chunk in mem.knowledge_chunks:
            source = mem.knowledge_sources.get(chunk.source_id)
            vector_index.inner.upsert(chunk.chunk_id, chunk.embedding, {
                "mode": "knowledge",
                "chunk_id": chunk.chunk_id,
                "source_id": chunk.source_id,
                "direction": chunk.direction,
                "language": chunk.language,
                "title": chunk.title,
                "text": chunk.text,
                "page": chunk.page,
            })
            keyword_index.inner.upsert(chunk.chunk_id, chunk.text)

    sync_loop = BackgroundLoop()
    sync_loop.start()
    limits_view = SyncServiceBridge(limits_service, sync_loop.loop)
    knowledge_rag_view = SyncServiceBridge(knowledge_rag, sync_loop.loop)
    document_rag_view = SyncServiceBridge(document_rag, sync_loop.loop)
    document_service_view = SyncServiceBridge(document_service, sync_loop.loop)

    from core.ratelimit import RateLimiter

    rate_limiters = {
        "user": RateLimiter("user", settings.rate_limit_per_user_rps, settings.rate_limit_per_user_burst),
        "ip": RateLimiter("ip", settings.rate_limit_per_ip_rps, settings.rate_limit_per_ip_burst),
    }

    return AppContainer(
        settings=settings, storage=mem, storage_async=storage_async,
        audit=audit, analytics=analytics,
        limits_service=limits_service, limits=limits_view,
        safety=safety, cta_rules=cta_rules,
        knowledge_rag=knowledge_rag_view,
        document_rag=document_rag_view, document_service=document_service_view,
        registry=registry, ctx=ctx, orchestrator=orchestrator, llm=llm,
        vector_index=vector_index, keyword_index=keyword_index, embedder=embedder,
        db=None, jobs=[], sync_loop=sync_loop, rate_limiters=rate_limiters,
        profile_degradations=degradations,
    )


async def build_container_async(settings: Settings | None = None, seed: bool = False,
                                seed_source: str = "demo") -> AppContainer:
    """Prod/staging/load-профиль: PostgreSQL + pgvector (обязательны), fail-fast."""
    settings = settings or load_settings()
    violations = settings.validate_profile()
    if violations:
        # Явная ошибка запуска: прод-профиль с memory-бэкендами недопустим
        raise RuntimeError("Отказ старта (fail-fast): " + "; ".join(violations))

    db = PgStorage(
        settings.database_url,
        pool_min=settings.db_pool_min, pool_max=settings.db_pool_max,
        command_timeout_s=settings.db_command_timeout_s,
    )
    await db.init()
    audit = PgAuditLog(storage=db)
    analytics = AnalyticsSink()

    embedder_sync = build_embedder(settings)   # prod: реальный провайдер или явный флаг
    embedder = wrap_async_embedder(embedder_sync)
    vector_index = build_vector_index(settings, pool=db.pool)
    keyword_index = build_keyword_index(settings, pool=db.pool)

    limits_service, safety, cta_rules, document_service, knowledge_rag, document_rag = \
        _common_components(settings, db, embedder, vector_index, keyword_index, audit, analytics)

    registry = ToolRegistry()
    ctx = ServiceContext(
        settings=settings, storage=db, audit=audit, analytics=analytics,
        limits=limits_service, safety=safety, cta_rules=cta_rules,
        knowledge_rag=knowledge_rag, document_rag=document_rag,
        document_service=document_service,
        rag_retrieval_logs=RagRetrievalLogSink(storage=db),
        file_staging=DiskFileStaging(settings.staging_dir),
    )
    register_all(registry)

    llm = LLMClient(settings)
    rag_gate = Gate("rag", settings.rag_gate_size, settings.rag_gate_wait_s)
    llm_gate = Gate("llm", settings.llm_gate_size, settings.llm_gate_wait_s)
    orchestrator = Orchestrator(settings, db, registry, ctx, llm, audit, rag_gate, llm_gate)

    degradations: list[str] = []
    if settings.embedding_model_id.startswith("demo-hashing"):
        degradations.append("embedding=demo-hashing (explicitly allowed non-prod embedding)")
    if settings.auth_mode != "oidc":
        degradations.append("auth=dev_header (non-production auth)")

    from core.jobs import PartitionMaintenance, RetentionWorker
    from core.ratelimit import RateLimiter

    retention = RetentionWorker(db, settings, audit, staging_dir=settings.staging_dir)
    partitions = PartitionMaintenance(db.pool, settings.partition_autocreate_months)
    jobs = [retention, partitions]

    rate_limiters = {
        "user": RateLimiter("user", settings.rate_limit_per_user_rps, settings.rate_limit_per_user_burst),
        "ip": RateLimiter("ip", settings.rate_limit_per_ip_rps, settings.rate_limit_per_ip_burst),
    }

    return AppContainer(
        settings=settings, storage=db, storage_async=db,
        audit=audit, analytics=analytics,
        limits_service=limits_service, limits=limits_service,
        safety=safety, cta_rules=cta_rules, knowledge_rag=knowledge_rag,
        document_rag=document_rag, document_service=document_service,
        registry=registry, ctx=ctx, orchestrator=orchestrator, llm=llm,
        vector_index=vector_index, keyword_index=keyword_index, embedder=embedder,
        db=db, jobs=jobs, sync_loop=None, rate_limiters=rate_limiters,
        profile_degradations=degradations,
    )


async def seed_corpus_into_pg(container: AppContainer, embedder=None) -> dict:
    """Демо-корпус в pgvector через ту же запись, что и переиндексация (ADR-004).
    Используется интеграционными тестами и staging; в prod корпус загружает
    scripts/reindex_corpus.py из утверждённых источников."""
    from rag.seed import SEED_CHUNKS, SEED_SOURCES

    settings = container.settings
    emb = embedder or container.embedder
    for s in SEED_SOURCES:
        await container.storage_async.add_knowledge_source(s)
    count = 0
    for i, (source_id, direction, language, text, page) in enumerate(SEED_CHUNKS):
        chunk_id = f"KC-{i:04d}"
        vector = await emb.embed(text)
        await container.vector_index.upsert(chunk_id, vector, {
            "mode": "knowledge", "chunk_id": chunk_id, "source_id": source_id,
            "direction": direction, "language": language,
            "title": "", "text": text, "page": page,
        })
        count += 1
    return {"sources": len(SEED_SOURCES), "chunks": count}
