"""Async-адаптер синхронного MemoryStorage (dev/тесты) для единого async-пути ядра.

Контракт репозитория не меняется (ADR-002): те же имена методов; здесь они
предоставлены в виде async-функций, делегирующих потокобезопасный MemoryStorage
(операции — in-memory dict под RLock, микросекунды, блокировки event loop нет).
В prod-профиле вместо этого используется core/storage_pg.py::PgStorage
(тот же async-интерфейс, транзакции PostgreSQL).
"""

from __future__ import annotations

from datetime import datetime

from .models import (
    Consultation, ConsultationSession, DocumentChunk, KnowledgeChunk, KnowledgeSource,
    LimitPeriod, Message, Subscription, Transaction, UploadedDocument, User,
)


class AsyncMemoryStorageAdapter:
    def __init__(self, inner) -> None:
        self.inner = inner

    # ---------- Пользователи ----------
    async def ensure_user(self, user_id: str, external_id: str = "") -> User:
        return self.inner.ensure_user(user_id, external_id)

    async def get_user(self, user_id: str) -> User:
        return self.inner.get_user(user_id)

    async def save_user(self, user: User) -> None:
        self.inner.save_user(user)

    # ---------- Сессии ----------
    async def create_session(self, session: ConsultationSession) -> ConsultationSession:
        return self.inner.create_session(session)

    async def get_session(self, session_id: str) -> ConsultationSession:
        return self.inner.get_session(session_id)

    async def save_session(self, session: ConsultationSession) -> None:
        self.inner.save_session(session)

    # ---------- Сообщения ----------
    async def add_message(self, message: Message) -> Message:
        return self.inner.add_message(message)

    async def get_messages(self, session_id: str) -> list[Message]:
        return self.inner.get_messages(session_id)

    # ---------- Консультации ----------
    async def add_consultation(self, consultation: Consultation) -> Consultation:
        return self.inner.add_consultation(consultation)

    async def get_consultation(self, consultation_id: str) -> Consultation | None:
        return self.inner.get_consultation(consultation_id)

    async def find_active_consultation(self, user_id: str, session_id: str) -> Consultation | None:
        return self.inner.find_active_consultation(user_id, session_id)

    async def save_consultation(self, consultation: Consultation) -> None:
        self.inner.save_consultation(consultation)

    # ---------- Лимиты и транзакции ----------
    async def get_or_create_period(self, user_id: str, period_start: datetime, period_end: datetime,
                                   limit_total: int, plan_type: str) -> LimitPeriod:
        return self.inner.get_or_create_period(user_id, period_start, period_end, limit_total, plan_type)

    async def save_period(self, period: LimitPeriod) -> None:
        self.inner.save_period(period)

    async def add_transaction(self, txn: Transaction) -> Transaction:
        return self.inner.add_transaction(txn)

    async def get_idempotent(self, idem_key: str) -> dict | None:
        return self.inner.get_idempotent(idem_key)

    async def put_idempotent(self, idem_key: str, result: dict) -> None:
        self.inner.put_idempotent(idem_key, result)

    # ---------- Документы ----------
    async def add_document(self, doc: UploadedDocument) -> UploadedDocument:
        return self.inner.add_document(doc)

    async def get_document(self, doc_id: str) -> UploadedDocument | None:
        return self.inner.get_document(doc_id)

    async def save_document(self, doc: UploadedDocument) -> None:
        self.inner.save_document(doc)

    async def session_documents(self, session_id: str) -> list[UploadedDocument]:
        return self.inner.session_documents(session_id)

    async def delete_document(self, doc_id: str) -> None:
        self.inner.delete_document(doc_id)

    async def add_document_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> None:
        self.inner.add_document_chunks(doc_id, chunks)

    async def count_document_chunks(self, doc_id: str) -> int:
        return self.inner.count_document_chunks(doc_id)

    # ---------- Knowledge base ----------
    async def add_knowledge_source(self, source: KnowledgeSource) -> None:
        self.inner.add_knowledge_source(source)

    async def add_knowledge_chunk(self, chunk: KnowledgeChunk) -> None:
        self.inner.add_knowledge_chunk(chunk)

    async def get_knowledge_source(self, source_id: str) -> KnowledgeSource | None:
        return self.inner.get_knowledge_source(source_id)

    # ---------- Подписки ----------
    async def get_subscription(self, user_id: str) -> Subscription:
        return self.inner.get_subscription(user_id)

    async def save_subscription(self, sub: Subscription) -> None:
        self.inner.save_subscription(sub)

    # ---------- Webhook idempotency ----------
    async def has_webhook_event(self, event_id: str) -> bool:
        return self.inner.has_webhook_event(event_id)

    async def put_webhook_event(self, event_id: str, payload: dict | None = None) -> None:
        self.inner.put_webhook_event(event_id, payload)

    # ---------- Ретеншн ----------
    async def delete_expired_documents(self, now: datetime | None = None) -> list[UploadedDocument]:
        return self.inner.delete_expired_documents(now)

    async def delete_audit_before(self, cutoff: datetime) -> int:
        return self.inner.delete_audit_before(cutoff)

    # ---------- Статус бэкенда ----------
    async def healthcheck(self) -> dict:
        return {"backend": "memory", "status": "ok"}

    @property
    def supports_atomic_limits(self) -> bool:
        """False: атомарность резерва в memory-профиле обеспечивает per-user RLock."""
        return False
