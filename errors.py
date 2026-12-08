"""Каталог ошибок и исключений по контрактам MCP tools (ТЗ §2, таблица контрактов).

Каждый код ошибки из ТЗ представлен здесь явно, чтобы сервер возвращал
структурированный JSON вместо исключений времени выполнения.

ADR-003 (production hardening): добавлены коды RATE_LIMITED (429) и
SERVICE_OVERLOADED (503) для backpressure-ответов — существующие коды не
менялись, контракты 12 MCP tools остались совместимыми.
"""

from __future__ import annotations


class ErrorCode:
    # Общие / лимиты
    AUTH_ERROR = "AUTH_ERROR"
    USER_NOT_FOUND = "USER_NOT_FOUND"
    DB_UNAVAILABLE = "DB_UNAVAILABLE"
    INVALID_REQUEST = "INVALID_REQUEST"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    ALREADY_RESERVED = "ALREADY_RESERVED"
    TRANSACTION_FAILED = "TRANSACTION_FAILED"
    CONSULTATION_ALREADY_LOGGED = "CONSULTATION_ALREADY_LOGGED"
    SESSION_NOT_FOUND = "SESSION_NOT_FOUND"
    # Knowledge RAG
    KNOWLEDGE_BASE_UNAVAILABLE = "KNOWLEDGE_BASE_UNAVAILABLE"
    NO_RESULTS = "NO_RESULTS"
    INVALID_DIRECTION = "INVALID_DIRECTION"
    SEARCH_TIMEOUT = "SEARCH_TIMEOUT"
    # Документы
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    FILE_CORRUPTED = "FILE_CORRUPTED"
    OCR_FAILED = "OCR_FAILED"
    VIRUS_DETECTED = "VIRUS_DETECTED"
    DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"
    DOCUMENT_ACCESS_DENIED = "DOCUMENT_ACCESS_DENIED"
    DOCUMENT_NOT_PROCESSED = "DOCUMENT_NOT_PROCESSED"
    NO_RELEVANT_CHUNKS = "NO_RELEVANT_CHUNKS"
    # CTA / биллинг
    CTA_CONFIG_NOT_FOUND = "CTA_CONFIG_NOT_FOUND"
    LINK_GENERATION_FAILED = "LINK_GENERATION_FAILED"
    BILLING_UNAVAILABLE = "BILLING_UNAVAILABLE"
    BOOKING_UNAVAILABLE = "BOOKING_UNAVAILABLE"
    # Safety
    CLASSIFICATION_FAILED = "CLASSIFICATION_FAILED"
    # Backpressure / rate limiting (ADR-003): быстрые отказы вместо зависания
    RATE_LIMITED = "RATE_LIMITED"
    SERVICE_OVERLOADED = "SERVICE_OVERLOADED"


# HTTP-статусы по умолчанию для новых кодов задаются в местах возбуждения;
# Retry-After проставляется transport-слоем для RATE_LIMITED/SERVICE_OVERLOADED.
RETRY_AFTER_CODES = {ErrorCode.RATE_LIMITED, ErrorCode.SERVICE_OVERLOADED}


class MCPError(Exception):
    """Ошибка MCP-операции с машинным кодом и человекочитаемым сообщением."""

    def __init__(self, code: str, message: str, http_status: int = 400, retry_after: float | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.retry_after = retry_after

    def to_dict(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}


VALID_DIRECTIONS = ("ihd", "blood_pressure", "arrhythmia", "heart_failure", "other")
