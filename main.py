"""Точка входа FastAPI: Backend API + MCP transport (/mcp) + health + metrics.

Профили:
- dev/test (default): in-memory бэкенды, создаётся синхронно — совместим с
  TestClient и прежними 25 тестами; /healthz помечает degraded/non-production.
- postgres/pgvector (prod/staging/load): контейнер собирается в lifespan
  (async), запускаются jobs (ретеншн, партиции, audit-worker); при
  недоступности PostgreSQL приложение не стартует (fail-fast, ADR-001).
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from .api.routes import router as api_router
from .config import Settings, load_settings
from .middleware import ObservabilityMiddleware

logger = logging.getLogger("app")


def _configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def create_app(settings: Settings | None = None, seed: bool = True,
               seed_pg: bool = False) -> FastAPI:
    """Создание приложения. Для pg-профиля контейнер собирается в lifespan."""
    settings = settings or load_settings()
    _configure_logging(settings)
    app = FastAPI(title=settings.app_name, version="0.2.0")

    if not settings.is_production and settings.vector_backend == "memory" and settings.storage_backend == "memory":
        # Dev-профиль: синхронная сборка как в baseline (совместимость тестов)
        from .services import build_container

        container = build_container(seed=seed, settings=settings)
        app.state.container = container
        app.state.pending_seed_pg = False
    else:
        # pg-профиль: сборка в lifespan (async init пула, jobs, seed корпуса)
        app.state.container = None
        app.state.pending_settings = settings
        app.state.pending_seed_pg = seed_pg

    @app.on_event("startup")
    async def _startup() -> None:
        if app.state.container is None:
            from .services import build_container_async, seed_corpus_into_pg

            container = await build_container_async(app.state.pending_settings)
            app.state.container = container
            logger.warning(
                "container started: storage=%s vector=%s embedder=%s degradations=%s",
                settings.storage_backend, settings.vector_backend, settings.embedding_model_id,
                container.profile_degradations or "none",
            )
            if app.state.pending_seed_pg:
                report = await seed_corpus_into_pg(container)
                logger.info("pg seed: %s", report)
        for job in app.state.container.jobs:
            job.start()
        if hasattr(app.state.container.audit, "start"):
            await app.state.container.audit.start(app.state.container.db or app.state.container.storage_async)

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        container = app.state.container
        if container is None:
            return
        for job in container.jobs:
            try:
                await job.stop()
            except Exception:  # noqa: BLE001
                logger.exception("job stop failed")
        if hasattr(container.audit, "stop"):
            await container.audit.stop()
        if container.db is not None:
            await container.db.close()

    app.include_router(api_router)

    from mcp_server.transport import build_mcp_router
    from mcp_server.registry import AuthContext

    def ctx_provider(request: Request):
        # Идентичность для MCP-вызовов — из доверенных заголовков шлюза
        # (dev_header); в проде — из проверенного OIDC-токена.
        user_id = request.headers.get("X-User-Id", "")
        auth = AuthContext(user_id=user_id, role=request.headers.get("X-User-Role", "user")) if user_id else None
        return {"services": app.state.container.ctx, "auth": auth}

    app.include_router(build_mcp_router(lambda request: app.state.container.registry, ctx_provider))
    app.add_middleware(ObservabilityMiddleware)

    @app.get("/healthz")
    async def health():
        container = app.state.container
        settings = container.settings
        degradations = list(container.profile_degradations)
        db_status = "ok"
        if container.db is not None:
            try:
                await container.db.healthcheck()
            except Exception as exc:  # noqa: BLE001
                db_status = f"unavailable: {type(exc).__name__}"
                degradations.append("database_unavailable")
        vector_status = "ok"
        try:
            vector_status = await container.vector_index.healthcheck()
            vector_status = vector_status.get("status", "ok")
        except Exception as exc:  # noqa: BLE001
            vector_status = f"unavailable: {type(exc).__name__}"
            degradations.append("vector_index_unavailable")

        knowledge_chunks = 0
        if hasattr(container.storage, "knowledge_chunks"):
            knowledge_chunks = len(container.storage.knowledge_chunks)

        healthy = "database_unavailable" not in degradations and "vector_index_unavailable" not in degradations
        body = {
            "status": "ok" if healthy else "unavailable",
            "app": settings.app_name,
            "env": settings.env,
            "backends": {
                "storage": settings.storage_backend,
                "vector": settings.vector_backend,
                "embedding": settings.embedding_model_id,
                "database": db_status,
            },
            "degraded": bool(degradations),
            "non_production": not settings.is_production,
            "degradations": degradations,
            "knowledge_chunks": knowledge_chunks,
        }
        return JSONResponse(body, status_code=200 if healthy else 503)

    @app.get("/metrics")
    async def metrics():
        from core.metrics import METRICS

        container = app.state.container
        pg_stats = container.db.pool_stats() if container.db is not None else {}
        if pg_stats:
            METRICS.gauge("cardio_db_pool_size", "Database pool: max connections").set(pg_stats.get("max", 0))
            METRICS.gauge("cardio_db_pool_in_use", "Database pool: connections currently checked out").set(
                pg_stats.get("size", 0) - pg_stats.get("idle", 0)
            )
        return PlainTextResponse(METRICS.render(), media_type="text/plain; version=0.0.4")

    return app


app = create_app()
