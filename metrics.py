"""Минимальный потокобезопасный сборщик метрик в формате Prometheus (без зависимостей).

Этап C (наблюдаемость): RED (rate/errors/duration по эндпоинтам), USE (утилизация
пулов и гейтов), latency-гистограммы по стадиям обработки сообщения
(safety → limit → rag → llm → total) и счётчики fail-closed / DB_UNAVAILABLE.

Все счётчики атомарны через threading.Lock; экспорт — текстом на GET /metrics.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter


_METRIC_NAME_RE = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")


class Counter:
    def __init__(self, name: str, help_text: str) -> None:
        if not _METRIC_NAME_RE.match(name):
            raise ValueError(f"bad metric name: {name}")
        self.name = name
        self.help_text = help_text
        self._values: dict[str, float] = {}
        self._lock = threading.Lock()

    def inc(self, value: float = 1.0, **labels) -> None:
        label_key = _label_key(labels)
        with self._lock:
            self._values[label_key] = self._values.get(label_key, 0.0) + value

    def value(self, **labels) -> float:
        with self._lock:
            return self._values.get(_label_key(labels), 0.0)

    def render(self) -> str:
        lines = [f"# HELP {self.name} {self.help_text}", f"# TYPE {self.name} counter"]
        with self._lock:
            items = sorted(self._values.items())
        for label_key, v in items:
            lines.append(f"{self.name}{label_key} {v:.0f}" if float(v).is_integer() else f"{self.name}{label_key} {v}")
        return "\n".join(lines) + "\n"


class Gauge:
    def __init__(self, name: str, help_text: str) -> None:
        self.name = name
        self.help_text = help_text
        self._values: dict[str, float] = {}
        self._lock = threading.Lock()

    def set(self, value: float, **labels) -> None:
        with self._lock:
            self._values[_label_key(labels)] = float(value)

    def render(self) -> str:
        lines = [f"# HELP {self.name} {self.help_text}", f"# TYPE {self.name} gauge"]
        with self._lock:
            items = sorted(self._values.items())
        for label_key, v in items:
            lines.append(f"{self.name}{label_key} {v}")
        return "\n".join(lines) + "\n"


class Histogram:
    """Cumulative гистограмма с фиксированными границами (секунды по умолчанию)."""

    def __init__(self, name: str, help_text: str, buckets: tuple[float, ...] = (
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
    )) -> None:
        self.name = name
        self.help_text = help_text
        self.buckets = tuple(sorted(buckets))
        self._counts: dict[str, list[int]] = {}
        self._sums: dict[str, float] = {}
        self._totals: dict[str, int] = {}
        self._lock = threading.Lock()

    def observe(self, value: float, **labels) -> None:
        key = _label_key(labels)
        with self._lock:
            counts = self._counts.setdefault(key, [0] * len(self.buckets))
            for i, b in enumerate(self.buckets):
                if value <= b:
                    counts[i] += 1
            self._sums[key] = self._sums.get(key, 0.0) + value
            self._totals[key] = self._totals.get(key, 0) + 1

    def render(self) -> str:
        lines = [f"# HELP {self.name} {self.help_text}", f"# TYPE {self.name} histogram"]
        with self._lock:
            keys = sorted(self._counts.keys())
            snapshot = {k: (list(self._counts[k]), self._sums.get(k, 0.0), self._totals.get(k, 0)) for k in keys}
        for key, (counts, total_sum, total) in snapshot.items():
            for i, b in enumerate(self.buckets):
                lines.append(f'{self.name}_bucket{key[:-1]}le="{_fmt(b)}"}} {counts[i]}')
            lines.append(f'{self.name}_bucket{key[:-1]}le="+Inf"}} {total}')
            lines.append(f"{self.name}_sum{key} {total_sum}")
            lines.append(f"{self.name}_count{key} {total}")
        return "\n".join(lines) + "\n"

    def percentile(self, p: float, **labels) -> float | None:
        """Оценка перцентиля по последнему snapshot (для отчётов, не для /metrics)."""
        key = _label_key(labels)
        with self._lock:
            counts = list(self._counts.get(key, []))
            total = self._totals.get(key, 0)
        if not total:
            return None
        target = total * p
        cum = 0
        for i, c in enumerate(counts):
            cum += c
            if cum >= target:
                return self.buckets[i]
        return math.inf


def _label_key(labels: dict) -> str:
    if not labels:
        return ""
    pairs = ",".join(f'{k}="{_escape(str(v))}"' for k, v in sorted(labels.items()))
    return "{" + pairs + "}"


def _escape(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt(b: float) -> str:
    return str(int(b)) if float(b).is_integer() else repr(b)


class MetricsRegistry:
    def __init__(self) -> None:
        self._metrics: dict[str, object] = {}
        self._lock = threading.Lock()

    def counter(self, name: str, help_text: str) -> Counter:
        with self._lock:
            if name not in self._metrics:
                self._metrics[name] = Counter(name, help_text)
            return self._metrics[name]  # type: ignore[return-value]

    def gauge(self, name: str, help_text: str) -> Gauge:
        with self._lock:
            if name not in self._metrics:
                self._metrics[name] = Gauge(name, help_text)
            return self._metrics[name]  # type: ignore[return-value]

    def histogram(self, name: str, help_text: str, buckets=None) -> Histogram:
        with self._lock:
            if name not in self._metrics:
                self._metrics[name] = Histogram(name, help_text, buckets if buckets is not None else Histogram.__init__.__defaults__[0])
            return self._metrics[name]  # type: ignore[return-value]

    def render(self) -> str:
        with self._lock:
            metrics = list(self._metrics.values())
        return "".join(m.render() for m in metrics)  # type: ignore[attr-defined]


# --- Канонические метрики приложения (регистрируются один раз) ---

REQUESTS_TOTAL_HELP = "HTTP requests total by endpoint and status"

STAGE_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 10.0)


def build_default_registry() -> MetricsRegistry:
    reg = MetricsRegistry()
    reg.counter("cardio_requests_total", REQUESTS_TOTAL_HELP)
    reg.counter("cardio_fail_closed_total", "Fail-closed refusals (no unverified medical answer served)")
    reg.counter("cardio_db_unavailable_total", "DB_UNAVAILABLE errors by tool")
    reg.counter("cardio_rate_limited_total", "Requests rejected by rate limiting / backpressure")
    reg.counter("cardio_mcp_calls_total", "MCP tool calls by name and status")
    reg.counter("cardio_rag_found_false_total", "RAG searches answered with found=false (honest refusal)")
    reg.counter("cardio_llm_calls_total", "LLM completions by provider result")
    reg.counter("cardio_audit_events_total", "Audit events recorded by tool and status")
    reg.gauge("cardio_inflight_requests", "Currently processing chat requests")
    reg.gauge("cardio_db_pool_size", "Database pool: max connections")
    reg.gauge("cardio_db_pool_in_use", "Database pool: connections currently checked out")
    reg.gauge("cardio_gate_waiters", "Backpressure gate waiters")
    reg.gauge("cardio_gate_active", "Backpressure gate active holders")
    reg.gauge("cardio_health_status", "1 = healthy, 0 = degraded/unavailable")
    for stage in ("safety", "limit", "reserve", "rag", "llm", "total"):
        reg.histogram(f"cardio_stage_latency_seconds", f"Latency of {stage} stage", STAGE_BUCKETS)
    return reg


METRICS = build_default_registry()


def stage_histogram(stage: str) -> Histogram:
    return METRICS.histogram("cardio_stage_latency_seconds", "Latency of processing stage", STAGE_BUCKETS)
