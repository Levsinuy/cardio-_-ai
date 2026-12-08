"""JSON Schema контрактов MCP tools (ТЗ §2 таблица «Контракты MCP tools»).

Каждый tool: вход (JSON Schema), структурированный JSON-ответ, ограничения и коды ошибок.
"""

from __future__ import annotations

TOOL_SCHEMAS: dict[str, dict] = {
    "check_consultation_limit": {
        "description": "Проверить остаток консультаций тарифа на календарный месяц. Free: 0–3.",
        "input": {
            "type": "object",
            "required": ["user_id"],
            "properties": {
                "user_id": {"type": "string"},
                "request_id": {"type": "string"},
            },
        },
        "errors": ["USER_NOT_FOUND", "AUTH_ERROR", "DB_UNAVAILABLE", "INVALID_REQUEST"],
    },
    "reserve_consultation": {
        "description": "Атомарное резервирование консультации до передачи вопроса LLM (ТЗ §10: обязательно к утверждению).",
        "input": {
            "type": "object",
            "required": ["user_id", "session_id", "idempotency_key"],
            "properties": {
                "user_id": {"type": "string"},
                "session_id": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
        },
        "errors": ["LIMIT_EXCEEDED", "ALREADY_RESERVED", "TRANSACTION_FAILED"],
    },
    "search_cardio_knowledge": {
        "description": "Гибридный поиск по утверждённой медицинской базе (только approved).",
        "input": {
            "type": "object",
            "required": ["query", "direction"],
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "direction": {"type": "string", "enum": ["ihd", "blood_pressure", "arrhythmia", "heart_failure", "other"]},
                "language": {"type": "string", "enum": ["ru", "en"]},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
            },
        },
        "errors": ["KNOWLEDGE_BASE_UNAVAILABLE", "NO_RESULTS", "INVALID_DIRECTION", "SEARCH_TIMEOUT"],
    },
    "parse_uploaded_document": {
        "description": "Обработать загруженный документ: антивирус, парсинг, OCR, чанки в Document RAG.",
        "input": {
            "type": "object",
            "required": ["user_id", "session_id", "file_id", "file_name", "mime_type"],
            "properties": {
                "user_id": {"type": "string"},
                "session_id": {"type": "string"},
                "file_id": {"type": "string"},
                "file_name": {"type": "string"},
                "mime_type": {"type": "string"},
            },
        },
        "errors": ["UNSUPPORTED_FORMAT", "FILE_TOO_LARGE", "FILE_CORRUPTED", "OCR_FAILED", "VIRUS_DETECTED"],
    },
    "answer_from_document": {
        "description": "Поиск строго по конкретному doc_id после проверки владельца; без Knowledge RAG.",
        "input": {
            "type": "object",
            "required": ["user_id", "doc_id", "query"],
            "properties": {
                "user_id": {"type": "string"},
                "doc_id": {"type": "string"},
                "query": {"type": "string", "minLength": 1},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
            },
        },
        "errors": ["DOCUMENT_NOT_FOUND", "DOCUMENT_ACCESS_DENIED", "DOCUMENT_NOT_PROCESSED", "NO_RELEVANT_CHUNKS"],
    },
    "create_cta": {
        "description": "Собрать CTA по reason/направлению; ссылки из backend-конфигурации; без продаж при critical.",
        "input": {
            "type": "object",
            "required": ["user_id", "context"],
            "properties": {
                "user_id": {"type": "string"},
                "context": {
                    "type": "object",
                    "required": ["direction", "reason"],
                    "properties": {
                        "direction": {"type": "string", "enum": ["ihd", "blood_pressure", "arrhythmia", "heart_failure", "other"]},
                        "reason": {"type": "string", "enum": ["limit_exhausted", "consultation_completed", "requires_in_person_review", "document_concerning_findings"]},
                        "limit_exhausted": {"type": "boolean"},
                        "requires_in_person_review": {"type": "boolean"},
                        "risk_level": {"type": "string", "enum": ["normal", "warning", "critical"]},
                        "plan": {"type": "string"},
                    },
                },
            },
        },
        "errors": ["CTA_CONFIG_NOT_FOUND", "LINK_GENERATION_FAILED"],
    },
    "log_consultation": {
        "description": "Финальное списание консультации; одно списание на консультацию, идемпотентно.",
        "input": {
            "type": "object",
            "required": ["user_id", "direction", "session_id", "consultation_id", "idempotency_key"],
            "properties": {
                "user_id": {"type": "string"},
                "direction": {"type": "string"},
                "session_id": {"type": "string"},
                "consultation_id": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
        },
        "errors": ["CONSULTATION_ALREADY_LOGGED", "LIMIT_EXCEEDED", "TRANSACTION_FAILED"],
    },
    "get_subscription_status": {
        "description": "Статус подписки и тарифа пользователя.",
        "input": {
            "type": "object",
            "required": ["user_id"],
            "properties": {"user_id": {"type": "string"}},
        },
        "errors": ["USER_NOT_FOUND", "BILLING_UNAVAILABLE"],
    },
    "get_document_status": {
        "description": "Статус обработки документа (проверка владельца обязательна).",
        "input": {
            "type": "object",
            "required": ["user_id", "doc_id"],
            "properties": {"user_id": {"type": "string"}, "doc_id": {"type": "string"}},
        },
        "errors": ["DOCUMENT_NOT_FOUND", "ACCESS_DENIED"],
    },
    "create_booking_link": {
        "description": "Ссылка на запись к врачу (API клиники); reason — основание.",
        "input": {
            "type": "object",
            "required": ["user_id", "direction", "reason"],
            "properties": {
                "user_id": {"type": "string"},
                "direction": {"type": "string"},
                "reason": {"type": "string"},
            },
        },
        "errors": ["BOOKING_UNAVAILABLE"],
    },
    "classify_emergency_signals": {
        "description": "Независимый safety-классификатор: normal/warning/critical; ошибка не означает отсутствие риска.",
        "input": {
            "type": "object",
            "required": ["message"],
            "properties": {
                "message": {"type": "string"},
                "language": {"type": "string"},
                "context": {"type": "object"},
            },
        },
        "errors": ["CLASSIFICATION_FAILED"],
    },
    "get_consultation_status": {
        "description": "Статус консультации сессии (активная/завершённая).",
        "input": {
            "type": "object",
            "required": ["session_id", "user_id"],
            "properties": {"session_id": {"type": "string"}, "user_id": {"type": "string"}},
        },
        "errors": ["SESSION_NOT_FOUND"],
    },
}
