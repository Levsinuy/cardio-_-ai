"""AC-05…AC-07: Knowledge RAG (ТЗ §9)."""

from __future__ import annotations

from tests.conftest import ask, make_session


def test_ac05_approved_source_with_citations(app_client):
    """AC-05: Given approved-источник релевантен; When задан вопрос;
    Then ответ опирается на найденные чанки и содержит проверяемые ссылки."""
    app, client = app_client
    container = app.state.container
    uid = "ac05-user"
    sid = make_session(client, uid, "blood_pressure")
    r = ask(client, uid, sid, "Что такое артериальная гипертензия и как измерять давление?")
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True
    assert len(body["citations"]) >= 1
    for c in body["citations"]:
        assert c["source_id"].startswith("SRC-")
        assert c["url"]                                     # проверяемая ссылка
        src = container.storage.knowledge_sources[c["source_id"]]
        assert src.status == "approved"                     # только approved
    # Ответ опирается на чанки: содержит содержательные фразы из базы
    answer = body["answer"]
    assert "гипертенз" in answer.lower() or "давлени" in answer.lower()
    # metadata сообщения: source_ids/chunk_ids/scores/citations/model_id/trace_id
    msgs = container.storage.get_messages(sid)
    meta = [m.metadata for m in msgs if m.role == "assistant"][-1]
    assert meta["source_ids"] and meta["chunk_ids"] and meta["model_id"] and meta["trace_id"]


def test_ac06_no_data_honest_refusal(app_client):
    """AC-06: Given данных нет; When задан вопрос; Then found=false, бот сообщает
    об отсутствии данных, не выдумывает ответ."""
    app, client = app_client
    uid = "ac06-user"
    sid = make_session(client, uid, "other")
    r = ask(client, uid, sid, "Как приготовить борщ?")
    body = r.json()
    assert body["found"] is False
    assert "нет данных" in body["answer"].lower()
    # Внутри ответа нет выдуманных фактов из внешних знаний (стаб отвечает отказом)
    assert "рецепт" not in body["answer"].lower()


def test_ac07_deprecated_and_draft_excluded(container):
    """AC-07: Given источник deprecated; When поиск; Then документ исключён.
    draft/archived тоже не допускаются в поиск."""
    kr = container.knowledge_rag
    # Запрос, лексически совпадающий с deprecated-чанком
    result = kr.search("устаревший текст старые пороговые значения давления", "blood_pressure", "ru", 10)
    source_ids = {r["source_id"] for r in result["results"]}
    assert "SRC-OLD-001" not in source_ids               # deprecated исключён
    result2 = kr.search("черновой текст не утверждён раздел", "other", "ru", 10)
    source_ids2 = {r["source_id"] for r in result2["results"]}
    assert "SRC-DRAFT-001" not in source_ids2            # draft исключён
    # Направление валидируется по контракту
    from core.errors import ErrorCode, MCPError
    import pytest
    with pytest.raises(MCPError) as exc:
        kr.search("любой вопрос", "neurology", "ru")
    assert exc.value.code == ErrorCode.INVALID_DIRECTION
