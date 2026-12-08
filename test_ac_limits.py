"""AC-01…AC-04: лимиты и биллинг (ТЗ §9 «Лимиты»)."""

from __future__ import annotations

import threading

import pytest

from core.errors import ErrorCode, MCPError
from core.models import ConsultationSession, ConsultationStatus, Plan
from tests.conftest import ask, complete_all, make_session


def test_ac01_free_limit_two_used_one_remaining(app_client):
    """AC-01: Given Free и использовано 2; When новый вопрос;
    Then remaining=1, резерв успешен, ответ разрешён."""
    app, client = app_client
    container = app.state.container
    uid = "ac01-user"
    burn_limit_qty = 2
    from tests.conftest import burn_limit
    burn_limit(client, container, uid, burn_limit_qty)

    limits = client.get("/api/v1/limits", headers={"X-User-Id": uid}).json()
    assert limits["plan"] == "free"
    assert limits["used"] == 2
    assert limits["remaining"] == 1

    sid = make_session(client, uid, "blood_pressure")
    r = ask(client, uid, sid, "Что такое гипертензия и как измерять давление?")
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True            # резерв успешен, ответ разрешён
    assert body["consultation_id"]


def test_ac02_limit_exhausted_blocked_with_cta(app_client):
    """AC-02: Given использовано 3 и активной сессии нет; When новый вопрос;
    Then remaining=0, ответ заблокирован, CTA показан, списания нет."""
    app, client = app_client
    container = app.state.container
    uid = "ac02-user"
    from tests.conftest import burn_limit
    burn_limit(client, container, uid, 3)

    limits = client.get("/api/v1/limits", headers={"X-User-Id": uid}).json()
    assert limits["remaining"] == 0 and limits["allowed"] is False

    txns_before = [t for t in container.storage.transactions if t.user_id == uid]
    sid = make_session(client, uid)
    r = ask(client, uid, sid, "Что такое тахикардия?")
    body = r.json()
    assert body["blocked_by_limit"] is True
    assert body["found"] is False
    cta = body["cta"]
    assert cta["reason"] == "limit_exhausted"
    assert cta["primary"]["type"] == "subscription"
    assert cta["secondary"]["type"] == "booking"
    txns_after = [t for t in container.storage.transactions if t.user_id == uid]
    assert len(txns_after) == len(txns_before)  # списания нет


def test_ac03_parallel_reserve_no_overspend(container):
    """AC-03: Given осталась одна консультация; When два параллельных запроса;
    Then резерв получает только один запрос; перерасход невозможен."""
    # used=2, remaining=1
    period = container.limits._period_for("ac03-user", Plan.FREE)
    period.used_count = 2
    container.storage.save_period(period)
    container.storage.ensure_user("ac03-user")
    for i in range(2):
        container.storage.create_session(
            ConsultationSession(
                id=f"ac03-s{i}", user_id="ac03-user", direction="other",
                started_at=container.limits.current_period()[0],
                last_activity_at=container.limits.current_period()[0],
            )
        )

    results = {}

    def worker(idx: int) -> None:
        try:
            results[idx] = container.limits.reserve_consultation(
                "ac03-user", f"ac03-s{i if False else idx}", f"idem-ac03-{idx}"
            )
        except MCPError as e:
            results[idx] = e

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    kinds = [type(v).__name__ for v in results.values()]
    assert "MCPError" in kinds and len(kinds) == 2        # ровно один получил ошибку
    succeeded = [v for v in results.values() if not isinstance(v, MCPError)]
    assert len(succeeded) == 1                             # резерв получил один запрос
    failed = [v for v in results.values() if isinstance(v, MCPError)]
    assert failed[0].code == ErrorCode.LIMIT_EXCEEDED
    period = container.limits._period_for("ac03-user", Plan.FREE)
    assert period.reserved_count == 1                      # перерасход невозможен


def test_ac04_log_consultation_idempotent(app_client):
    """AC-04: Given консультация списана; When повтор log_consultation с тем же
    idempotency_key; Then повторного списания нет."""
    app, client = app_client
    container = app.state.container
    uid = "ac04-user"
    sid = make_session(client, uid, "ihd")
    r = ask(client, uid, sid, "Что такое ишемическая болезнь сердца?")
    assert r.status_code == 200
    consultation_id = r.json()["consultation_id"]

    first = container.limits.log_consultation(
        user_id=uid, direction="ihd", session_id=sid,
        consultation_id=consultation_id, idempotency_key="idem-ac04",
    )
    assert first["charged"] is True
    used_after_first = container.limits._period_for(uid, Plan.FREE).used_count

    # Повтор с тем же idempotency_key возвращает тот же результат без списания
    repeat = container.limits.log_consultation(
        user_id=uid, direction="ihd", session_id=sid,
        consultation_id=consultation_id, idempotency_key="idem-ac04",
    )
    assert repeat == first
    assert container.limits._period_for(uid, Plan.FREE).used_count == used_after_first

    # Попытка списать уже учтённую консультацию другим ключом → ошибка контракта
    with pytest.raises(MCPError) as exc:
        container.limits.log_consultation(
            user_id=uid, direction="ihd", session_id=sid,
            consultation_id=consultation_id, idempotency_key="idem-ac04-other",
        )
    assert exc.value.code == ErrorCode.CONSULTATION_ALREADY_LOGGED
    assert container.limits._period_for(uid, Plan.FREE).used_count == used_after_first  # повторного списания нет
    # И резерв с тем же idempotency_key не дублируется
    res1 = container.limits.reserve_consultation(uid, sid, "idem-reserve-dup")
    res2 = container.limits.reserve_consultation(uid, sid, "idem-reserve-dup")
    assert res1["reservation_id"] == res2["reservation_id"]
