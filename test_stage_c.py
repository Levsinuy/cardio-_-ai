"""Этап C: backpressure, rate limiting, тайм-ауты стадий, наблюдаемость.

Проверяется быстрый отказ (429/503 + Retry-After) вместо зависания при
переполнении, fail-closed по тайм-ауту LLM, RED-метрики и сквозной trace_id.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.main import create_app
from core.errors import MCPError
from tests.pg_env import make_pg_settings


def stage_settings(**overrides):
    s = make_pg_settings(**overrides)  # щедрые rate-limits по умолчанию
    s.vector_backend = "memory"
    s.storage_backend = "memory"
    s.llm_timeout_s = overrides.get("llm_timeout_s", 2.0)
    return s


@pytest.fixture()
def stage_app():
    app = create_app(settings=stage_settings(), seed=True)
    with TestClient(app) as client:
        yield app, client


# ---------- Rate limiting: per-user burst → 429 + Retry-After ----------

def test_rate_limit_per_user_429_with_retry_after():
    settings = stage_settings(rate_limit_per_user_rps=0.01, rate_limit_per_user_burst=3)
    app = create_app(settings=settings, seed=True)
    with TestClient(app) as client:
        uid = "rl-user"
        # Пользователи должны существовать (GET /limits проверяет USER_NOT_FOUND)
        client.post("/api/v1/sessions", json={"direction": "other"}, headers={"X-User-Id": uid})
        client.post("/api/v1/sessions", json={"direction": "other"}, headers={"X-User-Id": "rl-user-2"})
        codes = []
        retry_after = None
        body_code = None
        for _ in range(8):
            r = client.get("/api/v1/limits", headers={"X-User-Id": uid})
            codes.append(r.status_code)
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                body_code = r.json()["detail"]["code"]
        assert 200 in codes
        assert 429 in codes, f"burst должен закончиться 429: {codes}"
        assert retry_after is not None and int(retry_after) >= 1
        assert body_code == "RATE_LIMITED"
        # Другой пользователь не затронут (изолированные бакеты)
        r = client.get("/api/v1/limits", headers={"X-User-Id": "rl-user-2"})
        assert r.status_code == 200


# ---------- Backpressure: гейт LLM → 503 SERVICE_OVERLOADED + Retry-After ----------

def test_llm_gate_saturation_returns_503_with_retry_after(stage_app):
    app, client = stage_app
    container = app.state.container

    # Медленный провайдер + маленький гейт
    import time as _time

    class SlowProvider:
        model_id = "slow-stub"

        def complete(self, system_prompt, messages, params):
            _time.sleep(0.35)
            from app.llm.stub_provider import StubCardioProvider

            return StubCardioProvider().complete(system_prompt, messages, params)

    container.llm.provider = SlowProvider()
    from core.backpressure import Gate

    container.llm_gate = Gate("llm", size=2, wait_s=0.05)
    container.orchestrator.llm_gate = container.llm_gate

    sids = []
    for i in range(8):
        r = client.post("/api/v1/sessions", json={"direction": "blood_pressure"}, headers={"X-User-Id": f"gate-user-{i}"})
        sids.append(r.json()["session_id"])

    from concurrent.futures import ThreadPoolExecutor

    def ask(i):
        return client.post("/api/v1/chat/message",
                           json={"session_id": sids[i], "message": "Что такое артериальная гипертензия?"},
                           headers={"X-User-Id": f"gate-user-{i}"})

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(ask, range(8)))

    codes = [r.status_code for r in results]
    assert codes.count(200) >= 1, "часть запросов должна проходить"
    assert 503 in codes, f"переполнение гейта должно давать 503: {codes}"
    over = [r for r in results if r.status_code == 503][0]
    assert over.json()["detail"]["code"] == "SERVICE_OVERLOADED"
    assert over.headers.get("Retry-After") is not None


# ---------- Тайм-аут LLM → fail-closed 503 ----------

def test_llm_timeout_fail_closed(stage_app):
    app, client = stage_app
    container = app.state.container

    class HangingProvider:
        model_id = "hanging-stub"

        def complete(self, system_prompt, messages, params):
            _time.sleep(2)

    container.llm.provider = HangingProvider()
    container.settings.llm_timeout_s = 0.3
    container.llm_max_retries = 0

    r = client.post("/api/v1/sessions", json={"direction": "other"}, headers={"X-User-Id": "timeout-user"})
    sid = r.json()["session_id"]
    resp = client.post("/api/v1/chat/message",
                       json={"session_id": sid, "message": "Что такое гипертензия?"},
                       headers={"X-User-Id": "timeout-user"})
    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "KNOWLEDGE_BASE_UNAVAILABLE"
    # В ответе нет выдуманного контента: fail-closed, не заглушка
    assert "найден" not in resp.json()["detail"]["message"].lower() or "LLM" in resp.json()["detail"]["message"]


# ---------- Наблюдаемость: метрики, трассировка, healthz ----------

def test_metrics_red_and_stage_histograms(stage_app):
    app, client = stage_app
    r = client.post("/api/v1/sessions", json={"direction": "blood_pressure"}, headers={"X-User-Id": "met-user"})
    sid = r.json()["session_id"]
    client.post("/api/v1/chat/message", json={"session_id": sid, "message": "Что такое гипертензия?"},
                headers={"X-User-Id": "met-user"})
    m = client.get("/metrics").text
    assert "cardio_requests_total" in m
    assert '"/api/v1/chat/message"' in m
    assert '"200"' in m
    assert 'cardio_stage_latency_seconds_count{stage="total"' in m
    assert 'cardio_stage_latency_seconds_count{stage="safety"' in m
    assert 'cardio_stage_latency_seconds_count{stage="limit"' in m
    assert 'cardio_stage_latency_seconds_count{stage="rag"' in m
    assert 'cardio_stage_latency_seconds_count{stage="llm"' in m
    assert "cardio_gate_active" in m


def test_trace_headers_echoed_end_to_end(stage_app):
    app, client = stage_app
    r = client.post("/api/v1/chat/message", json={"session_id": "no-such", "message": "x"},
                    headers={"X-User-Id": "trace-user", "X-Trace-Id": "trace-abc-123"})
    assert r.headers.get("X-Trace-Id") == "trace-abc-123"
    assert r.headers.get("X-Request-Id")
    # Проверка сквозного trace_id: metadata сообщения содержит тот же trace_id
    r2 = client.post("/api/v1/sessions", json={"direction": "other"}, headers={"X-User-Id": "trace-user"})
    sid = r2.json()["session_id"]
    client.post("/api/v1/chat/message", json={"session_id": sid, "message": "Что такое гипертензия?"},
                headers={"X-User-Id": "trace-user", "X-Trace-Id": "trace-abc-999"})
    session = client.get(f"/api/v1/sessions/{sid}", headers={"X-User-Id": "trace-user"}).json()
    metas = [m["metadata"] for m in session["messages"] if m["role"] == "assistant"]
    assert metas and metas[-1].get("trace_id") == "trace-abc-999"


def test_healthz_marks_memory_profile_degraded(stage_app):
    app, client = stage_app
    h = client.get("/healthz").json()
    assert h["status"] == "ok"
    assert h["non_production"] is True
    assert h["degraded"] is True
    assert any("vector_backend=memory" in d for d in h["degradations"])
    assert any("storage_backend=memory" in d for d in h["degradations"])
    assert h["backends"]["vector"] == "memory"


# ---------- Пулы и гейты: USE-метрики под нагрузкой ----------

async def test_gate_stats_reflect_active_holders(stage_app):
    app, client = stage_app
    container = app.state.container
    from core.backpressure import Gate

    gate = Gate("test-gate", size=2, wait_s=1.0)
    await gate.acquire()
    await gate.acquire()
    assert gate.stats["active"] == 2
    with pytest.raises(MCPError) as exc:
        await gate.acquire(0.05)
    assert exc.value.code == "SERVICE_OVERLOADED"
    gate.release()
    assert gate.stats["active"] == 1
    gate.release()
    assert gate.stats["active"] == 0
