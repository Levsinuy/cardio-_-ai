#!/usr/bin/env python
"""Сервер для нагрузочных прогонов (этап D): собственный PostgreSQL (pgserver) +
миграции + демо-корпус + uvicorn в одном процессе (pgserver останавливает БД на выходе).

Профиль = staging-like pg: vector_backend=pgvector, storage_backend=postgres,
demo-эмбеддинги явно разрешены (CARDIO_ALLOW_NONPROD_EMBEDDING), rate-limit per-IP
поднят (500 VU с 127.0.0.1 — иначе IP-бакет режет нагрузку; per-user остаётся).

Запуск: python scripts/run_load_server.py [--port 8800] [--users 5000]
Логин для проверки: curl http://127.0.0.1:8800/healthz
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pgserver


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8800)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--users", type=int, default=0, help="предзарегистрированные пользователи")
    args = parser.parse_args()

    data_dir = tempfile.mkdtemp(prefix="loadpg-")
    db = pgserver.get_server(data_dir)
    url = db.get_uri()
    print(f"load server pg: {url}", flush=True)

    from db.migrate import migrate

    params = {"VECTOR_DIMS": "256", "HNSW_M": "16", "HNSW_EF_CONSTRUCTION": "64", "FTS_CONFIG": "russian"}
    asyncio.run(migrate(url, params))

    from app.config import Settings
    from app.main import create_app
    from app.services import build_container_async, seed_corpus_into_pg

    settings = Settings()
    settings.env = "staging"
    settings.vector_backend = "pgvector"
    settings.storage_backend = "postgres"
    settings.database_url = url
    settings.vector_dims = 256
    settings.embedding_model_id = "demo-hashing-256"
    settings.embedding_dims = 256
    settings.allow_nonprod_embedding = True
    # 500 VU с одного IP: IP-лимит поднят, per-user остаётся прод-значением
    settings.rate_limit_per_ip_rps = 100000
    settings.rate_limit_per_ip_burst = 1000000
    settings.rate_limit_per_user_rps = 2.0
    settings.rate_limit_per_user_burst = 10
    settings.staging_dir = tempfile.mkdtemp(prefix="loadstage-")
    violations = settings.validate_profile()
    if violations:
        raise SystemExit("profile violations: " + "; ".join(violations))

    app = create_app(settings=settings, seed_pg=True)

    async def preload_users(n: int) -> None:
        if n <= 0:
            return
        container = app.state.container
        from core.models import ConsultationSession
        from core.repositories import utcnow

        for i in range(n):
            await container.storage.ensure_user(f"preload-user-{i}")
            await container.storage.create_session(ConsultationSession(
                id=f"preload-sess-{i}", user_id=f"preload-user-{i}",
                direction="blood_pressure", started_at=utcnow(), last_activity_at=utcnow(),
            ))
        print(f"preloaded {n} users", flush=True)

    import uvicorn

    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning",
                            access_log=False, loop="asyncio")
    server = uvicorn.Server(config)

    original_run = server.run

    async def serve():
        loop = asyncio.get_running_loop()
        await server.serve()

    # Совместить lifespan uvicorn и предзагрузку пользователей
    original_startup = server.startup

    async def startup(sockets=None):
        await original_startup(sockets)
        await preload_users(args.users)

    server.startup = startup
    server.run()


if __name__ == "__main__":
    main()
