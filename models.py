"""Основные сущности данных (ТЗ §8 «Основные сущности данных», §5 «Хранение и биллинг»).

Поля синхронизированы с db/schema.sql (PostgreSQL 16 + pgvector).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


class ConsultationStatus:
    CREATED = "CREATED"
    LIMIT_CHECK = "LIMIT_CHECK"
    RESERVED = "RESERVED"
    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"
    CHARGED = "CHARGED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


class DocumentStatus:
    UPLOADED = "uploaded"
    SCANNING = "scanning"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"
    REJECTED = "rejected"
    DELETED = "deleted"


class RiskLevel:
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"


class Plan:
    FREE = "free"
    PREMIUM = "premium"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


@dataclass
class User:
    id: str
    external_id: str
    created_at: datetime
    status: str = "active"
    locale: str = "ru"
    plan: str = Plan.FREE


@dataclass
class ConsultationSession:
    id: str
    user_id: str
    direction: str
    status: str = "active"          # active | completed | expired
    started_at: datetime = None
    completed_at: datetime | None = None
    charged: bool = False
    last_activity_at: datetime = None
    consultation_id: str | None = None  # активная (зарезервированная) консультация


@dataclass
class Message:
    id: str
    session_id: str
    role: str                        # user | assistant | system
    content: str
    created_at: datetime
    metadata: dict = field(default_factory=dict)


@dataclass
class Consultation:
    id: str
    user_id: str
    session_id: str
    direction: str
    status: str = ConsultationStatus.CREATED
    idempotency_key: str = ""
    reserved_at: datetime | None = None
    charged_at: datetime | None = None
    meaningful_answers: int = 0


@dataclass
class LimitPeriod:
    id: str
    user_id: str
    period_start: datetime
    period_end: datetime
    limit_total: int
    used_count: int = 0
    reserved_count: int = 0
    plan_type: str = Plan.FREE
    updated_at: datetime = None


@dataclass
class Transaction:
    transaction_id: str
    consultation_id: str
    user_id: str
    operation: str                   # RESERVE | CHARGE | RELEASE
    amount: int
    idempotency_key: str
    created_at: datetime


@dataclass
class UploadedDocument:
    id: str
    user_id: str
    session_id: str
    file_name: str
    mime_type: str
    storage_path: str
    status: str = DocumentStatus.UPLOADED
    pages_count: int = 0
    created_at: datetime = None
    expires_at: datetime | None = None
    extracted_text: str = ""
    language: str = "ru"
    warnings: list = field(default_factory=list)
    size_bytes: int = 0


@dataclass
class KnowledgeSource:
    """Метаданные источника (ТЗ §4): в поиск допускается только approved."""
    source_id: str
    title: str
    author: str
    published_at: str
    updated_at: str
    version: str
    language: str
    category: str
    url: str
    status: str = "approved"         # draft | approved | deprecated | archived
    next_review_at: str = ""


@dataclass
class KnowledgeChunk:
    chunk_id: str
    source_id: str
    direction: str
    language: str
    title: str
    text: str
    page: int = 1
    embedding: list | None = None


@dataclass
class DocumentChunk:
    """Чанк Document RAG (ТЗ §4 «Отдельный Document RAG»)."""
    doc_chunk_id: str
    doc_id: str
    user_id: str
    session_id: str
    text: str
    page: int
    embedding: list | None = None
    created_at: datetime = None


@dataclass
class Subscription:
    user_id: str
    plan: str = Plan.FREE
    active: bool = False
    subscription_id: str = ""
    activated_at: datetime | None = None
    expires_at: datetime | None = None
