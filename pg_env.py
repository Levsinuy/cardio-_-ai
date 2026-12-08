"""Инфраструктура pg-тестов: реальный PostgreSQL 16 + pgvector (pgserver).

Каждый тест-модуль получает выделенный экземпляр сервера (отдельный data dir),
схема применяется идемпотентным мигратором (db/migrate.py). Остановка сервера
в тесте отказа — SIGTERM postmaster'у (fail-closed проверяется на реальном
отключении БД, не на моке).
"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

import pgserver
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_pg_settings(**overrides):
    """Настройки pg-профиля для тестов: demo-hashing явно разрешён (staging-режим)."""
    from app.config import Settings

    s = Settings()
    s.env = overrides.pop("env", "dev")
    s.vector_backend = "pgvector"
    s.storage_backend = "postgres"
    s.embedding_model_id = "demo-hashing-256"
    s.embedding_dims = 256
    s.vector_dims = 256
    s.allow_nonprod_embedding = True
    s.rate_limit_per_user_rps = 500
    s.rate_limit_per_user_burst = 5000
    s.rate_limit_per_ip_rps = 5000
    s.rate_limit_per_ip_burst = 50000
    s.llm_gate_size = 5000
    s.rag_gate_size = 5000
    s.max_inflight_requests = 50000
    s.staging_dir = str(ROOT / ".tmp-staging")
    for k, v in overrides.items():
        setattr(s, k, v)
    return s


