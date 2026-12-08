"""MCP transport: JSON-RPC 2.0 поверх HTTP (Streamable HTTP в объёме MVP).

Поддержано:
- POST /mcp: methods `initialize`, `tools/list`, `tools/call`;
- заголовки MCP-Session-Id и MCP-Protocol-Version эхо-поддерживаются;
- ответы — application/json.

Отклонение от полной спецификации Streamable HTTP (SSE-поток ответов) отмечено
в README: в продакшне используется официальный MCP Python SDK с той же моделью
tools — обработчики и схемы переиспользуются без изменений (ТЗ §8: MCP Python SDK).
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from core.errors import MCPError


def build_mcp_router(registry, ctx_provider) -> APIRouter:
    """registry — ToolRegistry или callable(request) -> ToolRegistry (pg-профиль
    собирает контейнер в lifespan, реестр резолвится в момент запроса)."""
    router = APIRouter()

    def _registry(request: Request):
        if callable(registry) and not hasattr(registry, "list_tools"):
            return registry(request)
        return registry

    @router.post("/mcp")
    async def mcp_endpoint(request: Request):
        payload = await request.json()
        method = payload.get("method")
        rpc_id = payload.get("id")
        session_id = request.headers.get("Mcp-Session-Id") or str(uuid.uuid4())
        headers = {"Mcp-Session-Id": session_id, "MCP-Protocol-Version": "2025-06-18"}

        ctx = ctx_provider(request)
        reg = _registry(request)

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "serverInfo": {"name": "cardio-ai-mcp", "version": "0.1.0"},
                    "capabilities": {"tools": {"listChanged": False}},
                }
            elif method == "tools/list":
                result = {"tools": reg.list_tools()}
            elif method == "tools/call":
                params = payload.get("params", {})
                name = params.get("name")
                arguments = params.get("arguments", {})
                # Идентичность из доверенного контекста: заголовок авторизации backend
                auth = ctx["auth"]
                if auth is None:
                    raise MCPError("AUTH_ERROR", "Отсутствует доверенный контекст авторизации", 401)
                data = await reg.call(name, arguments, ctx["services"], auth)
                result = {
                    "content": [{"type": "text", "text": __import__("json").dumps(data, ensure_ascii=False)}],
                    "structuredContent": data,
                }
            else:
                raise MCPError("INVALID_REQUEST", f"Неизвестный метод: {method}", 400)

            body = {"jsonrpc": "2.0", "id": rpc_id, "result": result}
            return JSONResponse(body, headers=headers)
        except MCPError as e:
            body = {
                "jsonrpc": "2.0", "id": rpc_id,
                "error": {"code": e.http_status, "message": e.message, "data": {"code": e.code}},
            }
            return JSONResponse(body, status_code=e.http_status, headers=headers)

    @router.get("/mcp")
    async def mcp_get():
        return JSONResponse(
            {"error": "GET SSE stream не поддерживается в MVP; используйте POST JSON-RPC"},
            status_code=405,
        )

    return router
