"""Интеграционные тесты: Backend API, MCP transport, биллинг-webhook, сессии."""

from __future__ import annotations

import hashlib
import hmac

from tests.conftest import SAMPLE_HOLTER_TXT, ask, make_session


def test_direction_change_preserves_history_and_limit(app_client):
    """ТЗ §3: смена направления не сбрасывает историю и не восстанавливает лимит."""
    app, client = app_client
    container = app.state.container
    uid = "dir-user"
    sid = make_session(client, uid, "blood_pressure")
    ask(client, uid, sid, "Что такое гипертензия?")
    used_before = container.limits.check_consultation_limit(uid)["used"]
    history_before = len(container.storage.get_messages(sid))

    r = client.patch(f"/api/v1/sessions/{sid}/direction", json={"direction": "ihd"},
                     headers={"X-User-Id": uid})
    assert r.status_code == 200
    session = container.storage.get_session(sid)
    assert session.direction == "ihd"
    assert len(container.storage.get_messages(sid)) == history_before      # история цела
    assert container.limits.check_consultation_limit(uid)["used"] == used_before
    # Недопустимое направление отклоняется
    r2 = client.patch(f"/api/v1/sessions/{sid}/direction", json={"direction": "neuro"},
                      headers={"X-User-Id": uid})
    assert r2.status_code == 400 and r2.json()["detail"]["code"] == "INVALID_DIRECTION"


def test_mcp_transport_tools_list_and_call(app_client):
    """MCP transport: tools/list возвращает 12 контрактов, tools/call работает,
    идентичность из доверенного контекста."""
    app, client = app_client
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 200
    tools = r.json()["result"]["tools"]
    assert len(tools) == 12
    names = {t["name"] for t in tools}
    assert "reserve_consultation" in names and "classify_emergency_signals" in names

    # Вызов без доверенного контекста запрещён
    r = client.post("/mcp", json={
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "check_consultation_limit", "arguments": {"user_id": "hack"}},
    })
    assert r.status_code == 401

    # Вызов с контекстом: user_id берётся из заголовка, а не из аргументов
    # (пользователь должен существовать: создаём сессию через API)
    client.post("/api/v1/sessions", json={}, headers={"X-User-Id": "real-user"})
    r = client.post("/mcp", json={
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "check_consultation_limit", "arguments": {"user_id": "spoofed"}},
    }, headers={"X-User-Id": "real-user"})
    assert r.status_code == 200
    data = r.json()["result"]["structuredContent"]
    assert data["plan"] == "free"           # проверили именно real-user

    # Валидация схемы: недопустимое направление отклоняется
    r = client.post("/mcp", json={
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "search_cardio_knowledge",
                   "arguments": {"query": "x", "direction": "brain"}},
    }, headers={"X-User-Id": "real-user"})
    assert r.status_code == 400 and r.json()["error"]["data"]["code"] == "INVALID_REQUEST"


def test_billing_webhook_signature_and_uniqueness(app_client):
    """ТЗ §5: проверка подписи, уникальность event_id, повтор не активирует подписку."""
    app, client = app_client
    container = app.state.container
    secret = container.settings.billing_webhook_secret
    uid = "webhook-user"
    container.storage.ensure_user(uid)

    event = {
        "event_id": "evt-001", "type": "subscription_activated", "user_id": uid,
        "subscription_id": "sub-9", "plan": "premium",
        "activated_at": "2026-12-05T10:00:00+00:00", "expires_at": "2027-01-05T00:00:00+00:00",
    }
    raw = __import__("json").dumps(event).encode()
    sig = hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()

    # Неверная подпись
    r = client.post("/api/v1/billing/webhook", content=raw,
                    headers={"X-Signature": "bad", "Content-Type": "application/json"})
    assert r.status_code == 401
    # Корректная подпись → премиум
    r = client.post("/api/v1/billing/webhook", content=raw,
                    headers={"X-Signature": sig, "Content-Type": "application/json"})
    assert r.status_code == 200 and r.json()["plan"] == "premium"
    assert container.storage.get_user(uid).plan == "premium"
    # Повтор webhook не активирует подписку повторно
    r = client.post("/api/v1/billing/webhook", content=raw,
                    headers={"X-Signature": sig, "Content-Type": "application/json"})
    assert r.status_code == 200 and r.json()["status"] == "duplicate_ignored"
    # subscription_expired → Free, использованные консультации месяца сохранены
    container.limits._period_for(uid, "premium").used_count = 2
    container.storage.save_period(container.limits._period_for(uid, "premium"))
    exp = {"event_id": "evt-002", "type": "subscription_expired", "user_id": uid}
    raw2 = __import__("json").dumps(exp).encode()
    sig2 = hmac.new(secret.encode(), raw2, hashlib.sha256).hexdigest()
    r = client.post("/api/v1/billing/webhook", content=raw2,
                    headers={"X-Signature": sig2, "Content-Type": "application/json"})
    assert r.status_code == 200 and r.json()["plan"] == "free"
    assert r.json()["used_this_month"] == 2               # лимит не восстановлен


def test_auth_required(app_client):
    """Идентичность только из доверенного контекста: без X-User-Id → 401."""
    app, client = app_client
    r = client.get("/api/v1/limits")
    assert r.status_code == 401
    r = client.post("/api/v1/sessions", json={})
    assert r.status_code == 401


def test_session_messages_history(app_client):
    """GET сессии возвращает историю с metadata (source_ids, model_id, trace_id)."""
    app, client = app_client
    uid = "hist-user"
    sid = make_session(client, uid, "arrhythmia")
    ask(client, uid, sid, "Что такое аритмия?")
    r = client.get(f"/api/v1/sessions/{sid}", headers={"X-User-Id": uid})
    assert r.status_code == 200
    data = r.json()
    roles = [m["role"] for m in data["messages"]]
    assert "user" in roles and "assistant" in roles
    assistant_meta = [m["metadata"] for m in data["messages"] if m["role"] == "assistant"][0]
    assert "trace_id" in assistant_meta and "model_id" in assistant_meta
