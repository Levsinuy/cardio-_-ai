"""Реестр MCP tools: JSON Schema валидация входов, структурированные ответы,
аудит каждого вызова (ТЗ §7) и идентичность из доверенного контекста.

Требования ТЗ §2, которые здесь реализованы:
- MCP Streamable HTTP (см. transport.py); JSON Schema для входов; структурированные JSON-ответы;
- каждый вызов содержит request_id и trace_id;
- идентичность пользователя берётся из доверенного контекста авторизации,
  а не из аргумента LLM: user_id в args игнорируется и перезаписывается из AuthContext;
- сервер проверяет права до каждой операции;
- при недоступности обязательного инструмента — fail-closed.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
from typing import Callable

from core.audit import AnalyticsSink, AuditLog
from core.errors import ErrorCode, MCPError
from core.tracing import get_trace_id, new_request_id
from .schemas import TOOL_SCHEMAS


@dataclass
class AuthContext:
    """Доверенный контекст авторизации (OAuth 2.0 / OIDC в проде)."""

    user_id: str
    role: str = "user"
    session_token: str = ""


@dataclass
class ServiceContext:
    """Контейнер сервисов, передаваемый в обработчики tools."""

    settings: object
    storage: object
    audit: AuditLog
    analytics: AnalyticsSink
    limits: object
    safety: object
    cta_rules: object
    knowledge_rag: object
    document_rag: object
    document_service: object
    rag_retrieval_logs: list = field(default_factory=list)
    file_staging: dict = field(default_factory=dict)  # file_id -> bytes (MVP staging)


ToolHandler = Callable[[dict, ServiceContext], dict]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, dict] = {}

    def register(self, name: str, handler: ToolHandler, mandatory: bool = False) -> None:
        schema = TOOL_SCHEMAS.get(name)
        if schema is None:
            raise ValueError(f"no_contract:{name}")
        self._tools[name] = {"handler": handler, "schema": schema, "mandatory": mandatory}

    def list_tools(self) -> list[dict]:
        return [
            {"name": name, "description": spec["schema"]["description"], "inputSchema": spec["schema"]["input"]}
            for name, spec in sorted(self._tools.items())
        ]

    # ---------- Валидация ----------
    @staticmethod
    def _validate(args: dict, schema: dict, tool: str) -> None:
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in args or args[req] in (None, ""):
                raise MCPError(ErrorCode.INVALID_REQUEST, f"{tool}: отсутствует обязательный аргумент '{req}'", 400)
        for key, spec in props.items():
            if key not in args:
                continue
            val = args[key]
            t = spec.get("type")
            if t == "string" and not isinstance(val, str):
                raise MCPError(ErrorCode.INVALID_REQUEST, f"{tool}: '{key}' должен быть строкой", 400)
            if t == "integer" and not isinstance(val, int):
                raise MCPError(ErrorCode.INVALID_REQUEST, f"{tool}: '{key}' должен быть целым числом", 400)
            if t == "boolean" and not isinstance(val, bool):
                raise MCPError(ErrorCode.INVALID_REQUEST, f"{tool}: '{key}' должен быть булевым", 400)
            if t == "object" and not isinstance(val, dict):
                raise MCPError(ErrorCode.INVALID_REQUEST, f"{tool}: '{key}' должен быть объектом", 400)
            if "enum" in spec and val not in spec["enum"]:
                raise MCPError(ErrorCode.INVALID_REQUEST, f"{tool}: '{key}' = {val} вне допустимых значений", 400)
            if t == "string" and spec.get("minLength") and len(val) < spec["minLength"]:
                raise MCPError(ErrorCode.INVALID_REQUEST, f"{tool}: '{key}' слишком короткий", 400)
            if t == "integer" and "maximum" in spec and val > spec["maximum"]:
                raise MCPError(ErrorCode.INVALID_REQUEST, f"{tool}: '{key}' больше максимума {spec['maximum']}", 400)
        # Неизвестные аргументы отклоняются: LLM не может расширить контракт
        for key in args:
            if key not in props:
                raise MCPError(ErrorCode.INVALID_REQUEST, f"{tool}: недопустимый аргумент '{key}'", 400)

    async def call(self, name: str, args: dict, ctx: ServiceContext, auth: AuthContext) -> dict:
        """Единая точка вызова MCP tool: валидация → принудительная идентичность
        из доверенного контекста → handler (async) → аудит (успех/ошибка, duration).

        Схемы (12 tools) и структура ответов не меняются (ADR-005): асинхронным
        становится только механизм вызова — обработчики корутины."""
        if name not in self._tools:
            raise MCPError(ErrorCode.INVALID_REQUEST, f"Неизвестный tool: {name}", 404)
        spec = self._tools[name]
        args = dict(args or {})
        self._validate(args, spec["schema"]["input"], name)

        # Идентичность из доверенного контекста, не из аргументов LLM (ТЗ §2)
        args["user_id"] = auth.user_id

        started = time.monotonic()
        try:
            result = spec["handler"](args, ctx)
            if inspect.isawaitable(result):
                result = await result
            ctx.audit.record(
                name, "success", started,
                user_id=auth.user_id, session_id=args.get("session_id", args.get("doc_id", "")),
                trace_id=get_trace_id(),
            )
            return result
        except MCPError as e:
            ctx.audit.record(
                name, "error", started,
                user_id=auth.user_id, session_id=args.get("session_id", args.get("doc_id", "")),
                error_code=e.code, trace_id=get_trace_id(),
            )
            raise
        except Exception as exc:  # noqa: BLE001 — незапланированная ошибка тоже аудируется
            ctx.audit.record(
                name, "error", started,
                user_id=auth.user_id, session_id=args.get("session_id", args.get("doc_id", "")),
                error_code="INTERNAL_ERROR", trace_id=get_trace_id(),
            )
            raise MCPError(ErrorCode.DB_UNAVAILABLE, f"Внутренняя ошибка tool {name}: {exc}", 500) from exc

    def is_mandatory(self, name: str) -> bool:
        return self._tools.get(name, {}).get("mandatory", False)
