"""Sync-мост для совместимости тестов и скриптов (ADR-002/ADR-005).

Ядро асинхронно (этап C); существующие 25 тестов вызывают
`container.limits.reserve_consultation(...)` и т.п. синхронно из обычных
потоков (AC-03 проверяет параллельные резервы). SyncServiceBridge держит
выделенный фоновый event-loop и выполняет корутины через
run_coroutine_threadsafe(...).result() — потокобезопасно, несколько потоков
могут вызывать один сервис одновременно (это и требуется AC-03).

Используется ТОЛЬКО в dev/test-профиле. Prod-путь — полностью асинхронный.
"""

from __future__ import annotations

import asyncio
import inspect
import threading


class SyncServiceBridge:
    """Синхронный фасад над async-сервисом: любые методы доступны синхронно."""

    def __init__(self, service, loop: asyncio.AbstractEventLoop) -> None:
        object.__setattr__(self, "_service", service)
        object.__setattr__(self, "_loop", loop)

    def _run(self, coro):
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=30)

    def __getattr__(self, name: str):
        target = object.__getattribute__(self, "_service")
        attr = getattr(target, name)

        if inspect.iscoroutinefunction(attr):
            def sync_call(*args, **kwargs):
                return self._run(attr(*args, **kwargs))
            sync_call.__name__ = name
            return sync_call

        if inspect.iscoroutine(attr):
            return lambda *a, **k: self._run(attr)

        return attr

    # Прокидирование «сырых» атрибутов (например, storage), чтобы код вида
    # container.limits.storage.<attr> продолжал работать при необходимости.
    @property
    def service(self):
        return object.__getattribute__(self, "_service")


class BackgroundLoop:
    """Постоянный фоновый event-loop в отдельном потоке (один на приложение)."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()

    def start(self) -> asyncio.AbstractEventLoop:
        if self._loop is not None:
            return self._loop
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name="cardio-sync-bridge", daemon=True
        )
        self._thread.start()
        self._started.wait(timeout=10)
        return self._loop

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            self.start()
        return self._loop

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._started.set()
        self._loop.run_forever()

    def stop(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=5)
            self._loop.close()
            self._loop = None

    def run_coroutine(self, coro):
        loop = self.start()
        return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=120)
