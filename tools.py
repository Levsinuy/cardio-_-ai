"""Обработчики 12 MCP tools (ТЗ §2 контракты, §11 «MCP»).

Группы: limits / knowledge / documents / CTA / billing / safety.
Все ответы — структурированный JSON; ошибки — MCPError с кодами из контрактов.

Этап C (ADR-005): обработчики — корутины; контракты (имена, схемы, структура
ответов) не изменены. Критический путь: classify_emergency_signals остаётся
независимым от RAG/LLM/БД (чистый CPU, fail-closed — AC-16).
"""

from __future__ import annotations

import hashlib

from core.errors import ErrorCode, MCPError
from core.models import Plan, RiskLevel, ConsultationStatus
from core.repositories import utcnow
from core.tracing import new_request_id


# ================= limits =================

async def check_consultation_limit(args: dict, ctx) -> dict:
    try:
        return await ctx.limits.check_consultation_limit(args["user_id"], request_id=args.get("request_id") or new_request_id())
    except MCPError:
        raise
    except Exception as exc:
        raise MCPError(ErrorCode.DB_UNAVAILABLE, f"Биллинг недоступен: {exc}", 503) from exc


async def reserve_consultation(args: dict, ctx) -> dict:
    return await ctx.limits.reserve_consultation(args["user_id"], args["session_id"], args["idempotency_key"])


async def log_consultation(args: dict, ctx) -> dict:
    return await ctx.limits.log_consultation(
        args["user_id"], args["direction"], args["session_id"], args["consultation_id"], args["idempotency_key"]
    )


async def get_consultation_status(args: dict, ctx) -> dict:
    session = await ctx.storage.get_session(args["session_id"])
    if session.user_id != args["user_id"]:
        raise MCPError(ErrorCode.SESSION_NOT_FOUND, "Сессия не найдена для пользователя", 404)
    return {"status": session.status, "consultation_id": session.consultation_id}


# ================= knowledge =================

async def search_cardio_knowledge(args: dict, ctx) -> dict:
    query = args["query"]
    direction = args["direction"]
    language = args.get("language", "ru")
    top_k = args.get("top_k", ctx.settings.final_top_k)

    result = await ctx.knowledge_rag.search(query, direction, language, top_k)
    # Журнал retrieval (ТЗ §8: rag_retrieval_logs): без полного текста запроса
    ctx.rag_retrieval_logs.append({
        "session_id": args.get("session_id", ""),
        "query_hash": hashlib.sha256(query.encode()).hexdigest()[:16],
        "rag_mode": "knowledge",
        "source_ids": sorted({r["source_id"] for r in result["results"]}),
        "chunk_ids": [r["chunk_id"] for r in result["results"]],
        "top_score": result.get("confidence", 0.0),
        "created_at": utcnow().isoformat(),
    })
    return result


# ================= documents =================

async def parse_uploaded_document(args: dict, ctx) -> dict:
    file_id = args["file_id"]
    content = ctx.file_staging.get(file_id)
    if content is None:
        raise MCPError(ErrorCode.INVALID_REQUEST, f"Файл {file_id} не найден в staging", 404)
    doc = await ctx.document_service.upload(args["user_id"], args["session_id"], args["file_name"], content)
    ctx.file_staging.pop(file_id, None)
    ctx.analytics.track("document_uploaded", user_id=args["user_id"], doc_id=doc.id, status=doc.status)
    return {
        "doc_id": doc.id,
        "status": doc.status,
        "pages_count": doc.pages_count,
        "extracted_text": doc.extracted_text[:2000],  # текст в ответе tool ограничен
        "chunks_count": await ctx.storage.count_document_chunks(doc.id),
        "warnings": doc.warnings,
        "language": doc.language,
    }


async def answer_from_document(args: dict, ctx) -> dict:
    result = await ctx.document_rag.search(args["user_id"], args["doc_id"], args["query"], args.get("top_k"))
    ctx.rag_retrieval_logs.append({
        "session_id": "",
        "query_hash": hashlib.sha256(args["query"].encode()).hexdigest()[:16],
        "rag_mode": "document",
        "source_ids": [args["doc_id"]],
        "chunk_ids": [c["chunk_id"] for c in result.get("answer_context", [])],
        "top_score": result.get("confidence", 0.0),
        "created_at": utcnow().isoformat(),
    })
    return result


async def get_document_status(args: dict, ctx) -> dict:
    return await ctx.document_service.get_status(args["user_id"], args["doc_id"])


# ================= CTA / booking =================

async def create_cta(args: dict, ctx) -> dict:
    context = args["context"]
    user = await ctx.storage.get_user(args["user_id"])
    plan = context.get("plan") or getattr(user, "plan", Plan.FREE)
    cta = ctx.cta_rules.build(
        user_id=args["user_id"],
        direction=context["direction"],
        reason=context["reason"],
        limit_exhausted=context.get("limit_exhausted", False),
        requires_in_person_review=context.get("requires_in_person_review", False),
        risk_level=context.get("risk_level", RiskLevel.NORMAL),
        plan=plan,
    )
    if cta is None:
        # critical: коммерческие CTA запрещены (ТЗ §6) — не ошибка, а политика
        return {"cta": None, "policy": "commercial_cta_disabled_for_critical"}
    return {"cta": cta}


async def create_booking_link(args: dict, ctx) -> dict:
    links = ctx.settings.cta_links
    url = links.get("booking_url")
    if not url:
        raise MCPError(ErrorCode.BOOKING_UNAVAILABLE, "Сервис записи недоступен", 503)
    return {"booking_url": url, "direction": args["direction"], "reason": args["reason"]}


# ================= billing =================

async def get_subscription_status(args: dict, ctx) -> dict:
    sub = await ctx.storage.get_subscription(args["user_id"])
    return {"plan": sub.plan, "active": sub.active, "expires_at": sub.expires_at.isoformat() if sub.expires_at else None}


# ================= safety =================

def classify_emergency_signals(args: dict, ctx) -> dict:
    """Fail-closed (ТЗ §7, AC-16): любая ошибка классификатора → CLASSIFICATION_FAILED,
    не «отсутствие риска». Генерация при этом не запускается. Синхронный CPU-код:
    классификатор не зависит от БД/RAG/LLM."""
    try:
        return ctx.safety.classify(args["message"], args.get("language", "ru"), args.get("context"))
    except MCPError:
        raise
    except Exception as exc:  # noqa: BLE001 — намеренно: fail-closed
        raise MCPError(
            ErrorCode.CLASSIFICATION_FAILED,
            f"Классификатор недоступен; безопасная обработка невозможна: {exc}",
            503,
        ) from exc


# ================= регистрация =================

MANDATORY_TOOLS = {
    # Fail-closed (ТЗ §2): недоступность обязательного инструмента запрещает
    # выдачу неподтверждённого медицинского ответа
    "check_consultation_limit": True,
    "reserve_consultation": True,
    "classify_emergency_signals": True,
    "search_cardio_knowledge": True,
}


def register_all(registry) -> None:
    for fn, name, mandatory in [
        (check_consultation_limit, "check_consultation_limit", True),
        (reserve_consultation, "reserve_consultation", True),
        (log_consultation, "log_consultation", False),
        (get_consultation_status, "get_consultation_status", False),
        (search_cardio_knowledge, "search_cardio_knowledge", True),
        (parse_uploaded_document, "parse_uploaded_document", False),
        (answer_from_document, "answer_from_document", False),
        (get_document_status, "get_document_status", False),
        (create_cta, "create_cta", False),
        (create_booking_link, "create_booking_link", False),
        (get_subscription_status, "get_subscription_status", False),
        (classify_emergency_signals, "classify_emergency_signals", True),
    ]:
        registry.register(name, fn, mandatory=mandatory and name in MANDATORY_TOOLS)
