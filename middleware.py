"""HTTP middleware (этап C): rate limiting per-user/per-IP, backpressure
in-flight cap, request_id/trace_id сквозная трассировка, RED-метрики,
Retry-After для RATE_LIMITED/SERVICE_OVERLOADED."""

from __future__ import annotations

import inspect
import time

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from core.errors import MCPError, RETRY_AFTER_CODES
from core.metrics import METRICS
from core.tracing import new_request_id, set_trace_id


def maybe_await_result(value):
    """routes могут вызывать и async-сервис, и sync-мост: унифицируем результат."""
    return value


async def resolve(value):
    if inspect.isawaitable(value):
        return await value
    return value


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Контейнер читается из request.app.state (в pg-профиле собирается в lifespan)."""

    def __init__(self, app, container=None) -> None:
        super().__init__(app)

    def _container(self, request: Request):
        return request.app.state.container

    async def dispatch(self, request: Request, call_next):
        container = self._container(request)
        if container is None:
            return await call_next(request)
        started = time.monotonic()
        request_id = request.headers.get("X-Request-Id") or new_request_id()
        trace_id = request.headers.get("X-Trace-Id") or request_id
        set_trace_id(trace_id)

        inflight_gauge = METRICS.gauge("cardio_inflight_requests", "Currently processing chat requests")

        # --- Rate limiting (per-user, per-IP) ---
        settings = container.settings
        limited_by = None
        if request.url.path.startswith("/api/"):
            user_id = request.headers.get("X-User-Id", "")
            ip = request.client.host if request.client else "unknown"
            try:
                if user_id:
                    container.rate_limiters["user"].check(f"user:{user_id}")
                container.rate_limiters["ip"].check(f"ip:{ip}")
            except MCPError as e:
                limited_by = e

        if limited_by is not None:
            METRICS.counter("cardio_rate_limited_total", "Requests rejected by rate limiting / backpressure").inc(kind="rate_limit")
            response = JSONResponse(
                status_code=429,
                content={"detail": {"code": limited_by.code, "message": limited_by.message}},
                headers={"Retry-After": str(int(max(1, limited_by.retry_after or 1.0)))},
            )
            response.headers["X-Request-Id"] = request_id
            return response

        # --- Global in-flight cap (backpressure) ---
        inflight = getattr(container, "_inflight", None)
        if inflight is None:
            import threading

            inflight = {"n": 0, "lock": threading.Lock(), "max": settings.max_inflight_requests}
            container._inflight = inflight
        with inflight["lock"]:
            if inflight["n"] >= inflight["max"]:
                METRICS.counter("cardio_rate_limited_total", "Requests rejected by rate limiting / backpressure").inc(kind="inflight_cap")
                response = JSONResponse(
                    status_code=503,
                    content={"detail": {"code": "SERVICE_OVERLOADED", "message": "Перегрузка: слишком много одновременных запросов"}},
                    headers={"Retry-After": "1"},
                )
                response.headers["X-Request-Id"] = request_id
                return response
            inflight["n"] += 1
            inflight_gauge.set(inflight["n"])

        error_code = ""
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-Id"] = request_id
            response.headers["X-Trace-Id"] = trace_id
            return response
        except Exception as exc:
            error_code = type(exc).__name__
            raise
        finally:
            with inflight["lock"]:
                inflight["n"] -= 1
                inflight_gauge.set(inflight["n"])
            duration = time.monotonic() - started
            route = request.url.path
            if len(route) > 60:
                route = route[:60]
            METRICS.counter("cardio_requests_total", "HTTP requests total by endpoint and status").inc(
                endpoint=route, status=str(status_code)
            )
            METRICS.histogram("cardio_stage_latency_seconds", "Latency of processing stage").observe(
                duration, stage="http"
            )
