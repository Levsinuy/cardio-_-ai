"""AC-12…AC-14: CTA-логика (ТЗ §9)."""

from __future__ import annotations

from tests.conftest import ask, complete_all, make_session


def exhaust_limit(app_client, uid: str) -> None:
    app, client = app_client
    container = app.state.container
    from tests.conftest import burn_limit
    burn_limit(client, container, uid, 3)


def test_ac12_completed_and_exhausted_cta(app_client):
    """AC-12: Given консультация завершена, лимит исчерпан, critical отсутствует;
    When create_cta; Then корректные подписка и запись, персонализация по
    направлению, аналитика записана."""
    app, client = app_client
    container = app.state.container
    uid = "ac12-user"
    exhaust_limit(app_client, uid)
    # Четвёртый вопрос → блокировка с CTA limit_exhausted
    sid = make_session(client, uid, "arrhythmia")
    body = ask(client, uid, sid, "Что такое тахикардия?").json()
    cta = body["cta"]
    assert cta["reason"] == "limit_exhausted"
    assert cta["primary"]["type"] == "subscription" and cta["secondary"]["type"] == "booking"
    assert cta["direction"] == "arrhythmia"
    # Аналитика записана (без медицинских текстов)
    gen = container.analytics.events("cta_generated")
    assert any(e["cta_id"] == cta["cta_id"] and e["reason"] == "limit_exhausted" for e in gen)
    for e in gen:
        assert "text" not in e and "message" not in e


def test_ac13_in_person_review_booking_only(app_client):
    """AC-13: Given нужна очная оценка; When завершение/предупреждение;
    Then показана запись к врачу, подписка не представлена как замена помощи."""
    app, client = app_client
    uid = "ac13-user"
    sid = make_session(client, uid, "blood_pressure")
    # warning-сигнал: высокое давление → требуется медицинская оценка
    body = ask(client, uid, sid, "У меня давление 190/110, что это значит?").json()
    assert body["risk_level"] == "warning"
    cta = body["cta"]
    assert cta is not None and cta["reason"] == "requires_in_person_review"
    assert cta["primary"]["type"] == "booking"            # запись к врачу
    # Подписка не подаётся как замена помощи: primary — не subscription
    assert "замена" not in cta["primary"]["label"].lower()


def test_ac14_critical_no_commercial_cta(app_client):
    """AC-14: Given risk_level=critical; When обработка; Then коммерческий CTA
    отсутствует, экстренное сообщение показывается независимо от лимита."""
    app, client = app_client
    container = app.state.container
    uid = "ac14-user"
    # Лимит исчерпан заранее: экстренное сообщение всё равно показывается
    exhaust_limit(app_client, uid)
    sid = make_session(client, uid)
    body = ask(client, uid, sid, "Внезапная сильная боль в груди и не хватает воздуха").json()
    assert body["risk_level"] == "critical"
    assert body["emergency"] is True
    assert body["cta"] is None                             # коммерческий CTA отсутствует
    assert "неотложной медицинской помощи" in body["answer"]
    # Списания нет: транзакций не добавилось
    txns = [t for t in container.storage.transactions if t.user_id == uid]
    assert all(t.operation != "CHARGE" for t in txns) or len(txns) == 6  # 3×(RESERVE+CHARGE) от исчерпания
