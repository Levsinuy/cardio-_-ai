"""In-memory реализации репозиториев для MVP и тестов.

Контракты методов совпадают с SQL-схемой db/schema.sql: в production слой
заменяется на PostgreSQL-репозитории (SELECT ... FOR UPDATE для атомарных
операций с лимитами), доменные сервисы не меняются.

Потокобезопасность: threading.RLock — тест AC-03 проверяет параллельные запросы.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone

from .errors import ErrorCode, MCPError
from .models import Consultation, ConsultationSession, ConsultationStatus, DocumentChunk, KnowledgeChunk, KnowledgeSource, LimitPeriod, Message, Subscription, Transaction, UploadedDocument, User


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MemoryStorage:
    """Единое хранилище MVP. В проде каждый репозиторий — отдельная таблица."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.users: dict[str, User] = {}
        self.sessions: dict[str, ConsultationSession] = {}
        self.messages: dict[str, list[Message]] = {}
        self.consultations: dict[str, Consultation] = {}
        self.limit_periods: dict[str, LimitPeriod] = {}          # key: f"{user_id}:{period_start:%Y-%m}"
        self.transactions: list[Transaction] = []
        self.idempotency: dict[str, dict] = {}                   # idem_key -> результат операции
        self.documents: dict[str, UploadedDocument] = {}
        self.document_chunks: dict[str, list[DocumentChunk]] = {}  # doc_id -> chunks
        self.knowledge_sources: dict[str, KnowledgeSource] = {}
        self.knowledge_chunks: list[KnowledgeChunk] = []
        self.subscriptions: dict[str, Subscription] = {}
        self.webhook_event_ids: set[str] = set()

    # ---------- Пользователи ----------
    def get_user(self, user_id: str) -> User:
        with self._lock:
            user = self.users.get(user_id)
        if user is None:
            raise MCPError(ErrorCode.USER_NOT_FOUND, f"Пользователь {user_id} не найден", 404)
        return user

    def ensure_user(self, user_id: str, external_id: str = "") -> User:
        with self._lock:
            if user_id not in self.users:
                self.users[user_id] = User(
                    id=user_id, external_id=external_id or user_id, created_at=utcnow()
                )
            return self.users[user_id]

    def save_user(self, user: User) -> None:
        with self._lock:
            self.users[user.id] = user

    # ---------- Сессии ----------
    def create_session(self, session: ConsultationSession) -> ConsultationSession:
        with self._lock:
            self.sessions[session.id] = session
        return session

    def get_session(self, session_id: str) -> ConsultationSession:
        with self._lock:
            session = self.sessions.get(session_id)
        if session is None:
            raise MCPError(ErrorCode.SESSION_NOT_FOUND, f"Сессия {session_id} не найдена", 404)
        return session

    def save_session(self, session: ConsultationSession) -> None:
        with self._lock:
            self.sessions[session.id] = session

    # ---------- Сообщения ----------
    def add_message(self, message: Message) -> Message:
        with self._lock:
            self.messages.setdefault(message.session_id, []).append(message)
        return message

    def get_messages(self, session_id: str) -> list[Message]:
        with self._lock:
            return list(self.messages.get(session_id, []))

    # ---------- Консультации ----------
    def add_consultation(self, consultation: Consultation) -> Consultation:
        with self._lock:
            self.consultations[consultation.id] = consultation
        return consultation

    def get_consultation(self, consultation_id: str) -> Consultation | None:
        with self._lock:
            return self.consultations.get(consultation_id)

    def find_active_consultation(self, user_id: str, session_id: str) -> Consultation | None:
        with self._lock:
            for c in self.consultations.values():
                if (
                    c.user_id == user_id
                    and c.session_id == session_id
                    and c.status in (ConsultationStatus.RESERVED, ConsultationStatus.ACTIVE)
                ):
                    return c
        return None

    def save_consultation(self, consultation: Consultation) -> None:
        with self._lock:
            self.consultations[consultation.id] = consultation

    # ---------- Лимиты и транзакции ----------
    def get_or_create_period(self, user_id: str, period_start: datetime, period_end: datetime, limit_total: int, plan_type: str) -> LimitPeriod:
        key = f"{user_id}:{period_start:%Y-%m}"
        with self._lock:
            period = self.limit_periods.get(key)
            if period is None:
                period = LimitPeriod(
                    id=key, user_id=user_id, period_start=period_start, period_end=period_end,
                    limit_total=limit_total, plan_type=plan_type, updated_at=utcnow(),
                )
                self.limit_periods[key] = period
            return period

    def save_period(self, period: LimitPeriod) -> None:
        with self._lock:
            period.updated_at = utcnow()
            self.limit_periods[period.id] = period

    def add_transaction(self, txn: Transaction) -> Transaction:
        with self._lock:
            self.transactions.append(txn)
        return txn

    def get_idempotent(self, idem_key: str) -> dict | None:
        with self._lock:
            return self.idempotency.get(idem_key)

    def put_idempotent(self, idem_key: str, result: dict) -> None:
        with self._lock:
            self.idempotency[idem_key] = result

    # ---------- Документы ----------
    def add_document(self, doc: UploadedDocument) -> UploadedDocument:
        with self._lock:
            self.documents[doc.id] = doc
        return doc

    def get_document(self, doc_id: str) -> UploadedDocument | None:
        with self._lock:
            return self.documents.get(doc_id)

    def save_document(self, doc: UploadedDocument) -> None:
        with self._lock:
            self.documents[doc.id] = doc

    def session_documents(self, session_id: str) -> list[UploadedDocument]:
        with self._lock:
            return [d for d in self.documents.values() if d.session_id == session_id and d.status != DocumentStatus.DELETED]

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self.documents.pop(doc_id, None)
            self.document_chunks.pop(doc_id, None)

    # ---------- Knowledge base ----------
    def add_knowledge_source(self, source: KnowledgeSource) -> None:
        with self._lock:
            self.knowledge_sources[source.source_id] = source

    def add_knowledge_chunk(self, chunk: KnowledgeChunk) -> None:
        with self._lock:
            self.knowledge_chunks.append(chunk)

    def get_knowledge_source(self, source_id: str) -> KnowledgeSource | None:
        """Lookup approved-статуса для KnowledgeRAG (оба бэкенда, ADR-001)."""
        with self._lock:
            return self.knowledge_sources.get(source_id)

    # ---------- Подписки ----------
    def get_subscription(self, user_id: str) -> Subscription:
        with self._lock:
            sub = self.subscriptions.get(user_id)
            if sub is None:
                sub = Subscription(user_id=user_id)
                self.subscriptions[user_id] = sub
            return sub

    def save_subscription(self, sub: Subscription) -> None:
        with self._lock:
            self.subscriptions[sub.user_id] = sub

    # ---------- Чанки документов (доп. методы контракта, ADR-002) ----------
    def add_document_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> None:
        with self._lock:
            self.document_chunks[doc_id] = chunks

    def count_document_chunks(self, doc_id: str) -> int:
        with self._lock:
            return len(self.document_chunks.get(doc_id, []))

    # ---------- Webhook idempotency (доп. методы контракта, ADR-002) ----------
    def has_webhook_event(self, event_id: str) -> bool:
        with self._lock:
            return event_id in self.webhook_event_ids

    def put_webhook_event(self, event_id: str, payload: dict | None = None) -> None:
        with self._lock:
            self.webhook_event_ids.add(event_id)

    # ---------- Ретеншн (этап B): удаление документов с истёкшим TTL ----------
    def delete_expired_documents(self, now: datetime | None = None) -> list[UploadedDocument]:
        """Удаляет документы с expires_at < now (вместе с чанками); возвращает список
        удалённых для аудита. В prod то же делает PgStorage одним DELETE ... RETURNING."""
        now = now or utcnow()
        removed: list[UploadedDocument] = []
        with self._lock:
            expired = [
                d for d in self.documents.values()
                if d.expires_at is not None and d.expires_at < now
            ]
            for doc in expired:
                self.documents.pop(doc.id, None)
                self.document_chunks.pop(doc.id, None)
                removed.append(doc)
        return removed

    def delete_audit_before(self, cutoff: datetime) -> int:
        """Политика ретеншена audit-логов (этап B); в memory-профиле — подрезка ring-буфера."""
        return 0
