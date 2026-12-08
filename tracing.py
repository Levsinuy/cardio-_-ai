"""request_id / trace_id для каждого вызова (ТЗ §2: «Каждый вызов содержит request_id и trace_id»).

trace_id — общий для всей пользовательской операции (HTTP-запрос → оркестратор → MCP tools).
request_id — уникален для конкретного MCP-вызова.
"""

from __future__ import annotations

import contextvars
import uuid

_trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="")
_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def new_trace_id() -> str:
    tid = new_id("trace")
    _trace_id.set(tid)
    return tid


def set_trace_id(trace_id: str) -> str:
    _trace_id.set(trace_id)
    return trace_id


def get_trace_id() -> str:
    tid = _trace_id.get()
    if not tid:
        tid = new_trace_id()
    return tid


def new_request_id() -> str:
    rid = new_id("req")
    _request_id.set(rid)
    return rid


def get_request_id() -> str:
    rid = _request_id.get()
    return rid or new_request_id()
