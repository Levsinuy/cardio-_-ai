"""AC-08…AC-11: Document RAG (ТЗ §9) + NFR-06/NFR-10 (изоляция, удаление)."""

from __future__ import annotations

import fitz

from core.models import DocumentStatus
from tests.conftest import SAMPLE_HOLTER_TXT, SAMPLE_RECIPE_TXT, ask, make_session


def make_pdf_bytes() -> bytes:
    """Генерирует двухстраничный PDF с текстом обследований (латиница: базовый
    шрифт fitz не содержит кириллических глифов; RU/EN поддерживаются по ТЗ)."""
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 90), "Echocardiography report (page 1)")
    page1.insert_text((72, 110), "Left ventricular ejection fraction: 58%.")
    page1.insert_text((72, 130), "Left ventricular end-diastolic diameter: 4.9 cm.")
    page2 = doc.new_page()
    page2.insert_text((72, 90), "Aortic valve: leaflets thin, opening preserved.")
    page2.insert_text((72, 110), "No regurgitation. No pericardial effusion.")
    return doc.tobytes()


def upload(app_client, user_id: str, file_name: str, content: bytes, mime: str) -> dict:
    app, client = app_client
    sid = make_session(client, user_id, "other")
    r = client.post(
        "/api/v1/documents/upload",
        files={"file": (file_name, content, mime)},
        data={"session_id": sid},
        headers={"X-User-Id": user_id},
    )
    return r


def test_ac08_pdf_processed(app_client):
    """AC-08: Given корректный PDF 5 МБ (тестовый ~7 КБ); When parse_uploaded_document;
    Then проверка пройдена, текст и чанки созданы, статус processed."""
    app, client = app_client
    r = upload(app_client, "ac08-user", "echo.pdf", make_pdf_bytes(), "application/pdf")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == DocumentStatus.PROCESSED
    assert body["pages_count"] == 2
    assert body["chunks_count"] >= 1
    assert "ejection fraction" in body["extracted_text"].lower()


def test_ac09_document_mode_isolation(app_client):
    """AC-09: Given документ и дополнительные сведения в Knowledge RAG; When вопрос
    в режиме документа; Then поиск только по doc_id, ответ с цитатой и страницей,
    общая база не используется."""
    app, client = app_client
    container = app.state.container
    uid = "ac09-user"
    r = upload(app_client, uid, "holter.txt", SAMPLE_HOLTER_TXT.encode(), "text/plain")
    doc_id = r.json()["doc_id"]
    sid = make_session(client, uid, "arrhythmia")
    resp = ask(client, uid, sid, "Сколько экстрасистол зафиксировано и какая максимальная ЧСС?", doc_id=doc_id)
    body = resp.json()
    assert body["found"] is True and body["mode"] == "document"
    assert "213" in body["answer"] and "142" in body["answer"]
    for c in body["citations"]:
        assert c["doc_id"] == doc_id and "page" in c
    # Изоляция: последний retrieval-лог — document, knowledge-чанки не подмешаны
    assert container.ctx.rag_retrieval_logs[-1]["rag_mode"] == "document"
    assert "Артериальная гипертензия" not in body["answer"]
    # metadata сообщения: doc_id + citations по страницам
    msgs = container.storage.get_messages(sid)
    meta = [m.metadata for m in msgs if m.role == "assistant"][-1]
    assert meta["mode"] == "document" and meta["doc_id"] == doc_id


def test_ac10_access_denied_to_foreign_document(app_client):
    """AC-10: Given пользователь A запрашивает документ B; When answer_from_document;
    Then DOCUMENT_ACCESS_DENIED, текст не передан LLM, событие аудировано."""
    app, client = app_client
    container = app.state.container
    r = upload(app_client, "user-b", "holter.txt", SAMPLE_HOLTER_TXT.encode(), "text/plain")
    doc_id_b = r.json()["doc_id"]
    sid_a = make_session(client, "user-a", "other")

    resp = ask(client, "user-a", sid_a, "Сколько экстрасистол?", doc_id=doc_id_b)
    assert resp.status_code == 403
    assert resp.json()["detail"]["code"] == "DOCUMENT_ACCESS_DENIED"
    # Событие аудировано
    audit_events = container.audit.events("answer_from_document")
    assert any(e.status == "error" and e.error_code == "DOCUMENT_ACCESS_DENIED" for e in audit_events)
    # Текст документа не передан: ответа не сформировано
    msgs = container.storage.get_messages(sid_a)
    assert not any(m.role == "assistant" and "экстрасистол" in m.content.lower() for m in msgs)


def test_ac11_missing_info_no_external_knowledge(app_client):
    """AC-11: Given ответа в документе нет; When вопрос; Then found=false,
    внешние знания не подмешиваются."""
    app, client = app_client
    uid = "ac11-user"
    r = upload(app_client, uid, "recipes.txt", SAMPLE_RECIPE_TXT.encode(), "text/plain")
    doc_id = r.json()["doc_id"]
    sid = make_session(client, uid, "other")
    resp = ask(client, uid, sid, "Сколько экстрасистол зафиксировано на Холтере?", doc_id=doc_id)
    body = resp.json()
    assert body["found"] is False and body["mode"] == "document"
    assert "нет данных" in body["answer"].lower()
    # Knowledge-контент не подмешан
    assert "гипертенз" not in body["answer"].lower()


def test_nfr06_delete_removes_all_artifacts(app_client):
    """NFR-06: удаление документа убирает оригинал, текст, чанки, embeddings; аудит."""
    app, client = app_client
    container = app.state.container
    uid = "nfr06-user"
    r = upload(app_client, uid, "holter.txt", SAMPLE_HOLTER_TXT.encode(), "text/plain")
    doc_id = r.json()["doc_id"]
    assert len(container.storage.document_chunks[doc_id]) >= 1

    d = client.delete(f"/api/v1/documents/{doc_id}", headers={"X-User-Id": uid})
    assert d.status_code == 200 and d.json()["deleted"] is True
    assert container.storage.get_document(doc_id) is None
    assert container.storage.document_chunks.get(doc_id) is None      # чанки+embeddings
    events = container.audit.events("document_delete")
    assert any(e.details.get("doc_id") == doc_id for e in events)     # операция аудирована


def test_document_limits_enforced(app_client):
    """ТЗ §3: недопустимые форматы и превышение размера отклоняются."""
    app, client = app_client
    # exe-файл
    r = upload(app_client, "lim-user", "virus.exe", b"MZ\x90\x00", "application/octet-stream")
    assert r.status_code == 415 and r.json()["detail"]["code"] == "UNSUPPORTED_FORMAT"
    # EICAR-сигнатура → антивирус
    eicar = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    r = upload(app_client, "lim-user", "eicar.txt", eicar, "text/plain")
    assert r.status_code == 422 and r.json()["detail"]["code"] == "VIRUS_DETECTED"
    # > 20 МБ
    r = upload(app_client, "lim-user", "big.txt", b"a" * (21 * 1024 * 1024), "text/plain")
    assert r.status_code == 413 and r.json()["detail"]["code"] == "FILE_TOO_LARGE"
