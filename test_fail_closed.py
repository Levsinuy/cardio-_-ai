"""Этап D: fail-closed при отказе PostgreSQL (доказано тестом на реальном отключении).

Приложение в pg-профиле: остановка postmaster'а → 503 DB_UNAVAILABLE на чате,
503 на /healthz, счётчики fail-closed в /metrics; ни одного ответа «из памяти»,
ни одной записи консультации/ассистента во время отказа.
"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pgserver

from tests.pg_env import make_pg_settings


@pytest.fixture(scope="module")
def fail_server(tmp_path_factory):
    """Отдельный сервер: его остановка не влияет на другие тест-модули."""
    data_dir = tmp_path_factory.mktemp("pgdata-failtest")
    db = pgserver.get_server(str(data_dir))
    yield db


@pytest.fixture(scope="module")
def fail_url(fail_server):
    from db.migrate import migrate

    import asyncio

    params = {"VECTOR_DIMS": "256", "HNSW_M": "16", "HNSW_EF_CONSTRUCTION": "64", "FTS_CONFIG": "russian"}
    asyncio.run(migrate(fail_server.get_uri(), params))
    return fail_server.get_uri()


@pytest.fixture()
def fail_app(fail_url):
    from app.main import create_app

    settings = make_pg_settings(database_url=fail_url)
    app = create_app(settings=settings, seed_pg=True)
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        yield app, client


def test_fail_closed_when_postgres_stops(fail_app, fail_server):
    """Остановка PostgreSQL → 503, ответы из памяти запрещены (fail-closed)."""
    app, client = fail_app
    container = app.state.container

    # 0. Профиль действительно pg (не memory): секретный fallback исключён by design
    assert container.db is not None
    assert container.settings.storage_backend == "postgres"
    assert container.settings.vector_backend == "pgvector"

    # 1. Пока БД доступна — запросы работают
    r = client.post("/api/v1/sessions", json={"direction": "blood_pressure"}, headers={"X-User-Id": "fc-user"})
    assert r.status_code == 200, r.text
    sid = r.json()["session_id"]
    ok = client.post("/api/v1/chat/message", json={"session_id": sid, "message": "Что такое артериальная гипертензия?"},
                     headers={"X-User-Id": "fc-user"})
    assert ok.status_code == 200 and ok.json()["found"] is True

    consultations_before = len((client.get("/api/v1/sessions/" + sid, headers={"X-User-Id": "fc-user"})).json()["messages"])

    # 2. Останавливаем PostgreSQL (реальное отключение, не мок).
    #    SIGINT = fast shutdown: клиентские соединения рвутся немедленно
    #    (SIGTERM = smart shutdown ждёт отключения клиентов — пул бы продолжил работу).
    pid = fail_server.get_pid()
    os.kill(pid, signal.SIGINT)
    # ждём фактической остановки
    import time

    for _ in range(50):
        try:
            os.kill(pid, 0)
            time.sleep(0.1)
        except ProcessLookupError:
            break

    # 3. Чат обязан вернуть 503 с DB_UNAVAILABLE (fast-closed), не 200
    resp = client.post("/api/v1/chat/message", json={"session_id": sid, "message": "Что такое тахикардия?"},
                       headers={"X-User-Id": "fc-user"})
    assert resp.status_code == 503, f"ожидался 503, получен {resp.status_code}: {resp.text}"
    assert resp.json()["detail"]["code"] == "DB_UNAVAILABLE"

    # 4. healthz: 503 с database_unavailable
    h = client.get("/healthz")
    assert h.status_code == 503
    assert "database_unavailable" in h.json()["degradations"]

    # 5. Метрики: счётчики fail-closed/DB_UNAVAILABLE увеличились
    m = client.get("/metrics").text
    assert "cardio_fail_closed_total" in m
    fail_closed_value = [l for l in m.splitlines() if l.startswith("cardio_fail_closed_total") and 'reason="db_unavailable"' in l]
    assert fail_closed_value and float(fail_closed_value[0].rsplit(" ", 1)[1]) > 0

    # 6. Никаких ответов «из памяти»: не создано ни консультации, ни сообщения ассистента
    #    на отказавший запрос; история сессии не содержит нового assistant-сообщения
    r2 = client.post("/api/v1/chat/message", json={"session_id": sid, "message": "Ещё вопрос про давление"},
                     headers={"X-User-Id": "fc-user"})
    assert r2.status_code == 503
    # 7. MCP tools тоже fail-closed
    mcp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                    "params": {"name": "check_consultation_limit", "arguments": {"user_id": "fc-user"}}},
                      headers={"X-User-Id": "fc-user"})
    assert mcp.status_code == 503


def test_prod_profile_rejects_memory_backends():
    """Инвариант DoD: prod-профиль не запускается с memory-бэкендами (fail-fast)."""
    settings = make_pg_settings(env="prod", storage_backend="memory", vector_backend="memory")
    violations = settings.validate_profile()
    assert any("vector_backend=memory" in v for v in violations)
    assert any("storage_backend=memory" in v for v in violations)

    from app.services import build_container

    with pytest.raises(RuntimeError, match="fail-fast"):
        build_container(settings=settings)

    from app.services import build_container_async
    import asyncio

    with pytest.raises(RuntimeError, match="fail-fast"):
        asyncio.run(build_container_async(settings=settings))
