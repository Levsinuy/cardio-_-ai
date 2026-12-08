"""Конфигурация MVP (ТЗ §5, §8). Значения по умолчанию — из ТЗ.

Production hardening (docs/CAPACITY.md, ADR-001..004): добавлены профиль
окружения, выбор бэкендов (vector_backend / storage_backend), параметры пулов,
HNSW, тайм-аутов стадий, backpressure, rate limiting, партиционирования и
ретеншена. Все новые параметры читаются из переменных окружения.

Инвариант профиля: prod запрещает memory-бэкенды и демо-эмбеддинги без явного
флага CARDIO_ALLOW_NONPROD_EMBEDDING=1 (нарушение — ошибка запуска, не тихий откат).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_str(name: str, default: str) -> str:
    v = os.getenv(name)
    return v if v not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    return _env_str(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    # --- Общие ---
    app_name: str = "Cardio AI Assistant MVP"
    env: str = os.getenv("CARDIO_ENV", "dev")                # dev | test | staging | prod
    region: str = os.getenv("CARDIO_REGION", "")            # UK/EU/... : локализация 999/112 (ТЗ §10.16)

    # --- Бэкенды хранения (ADR-001/ADR-002) ---
    vector_backend: str = _env_str("VECTOR_BACKEND", "memory")     # memory | pgvector
    storage_backend: str = _env_str("STORAGE_BACKEND", "memory")   # memory | postgres
    database_url: str = os.getenv("DATABASE_URL", "")
    db_pool_min: int = _env_int("DB_POOL_MIN", 4)
    db_pool_max: int = _env_int("DB_POOL_MAX", 32)
    db_statement_cache_size: int = _env_int("DB_STATEMENT_CACHE_SIZE", 256)
    db_command_timeout_s: float = _env_float("DB_COMMAND_TIMEOUT_S", 5.0)
    vector_dims: int = _env_int("VECTOR_DIMS", 256)          # 3072 для text-embedding-3-large
    hnsw_m: int = _env_int("HNSW_M", 16)                     # HNSW m (graphs per node)
    hnsw_ef_construction: int = _env_int("HNSW_EF_CONSTRUCTION", 64)
    hnsw_ef_search: int = _env_int("HNSW_EF_SEARCH", 40)     # per-session, переопределяется вызовом
    fts_config: str = _env_str("FTS_CONFIG", "russian")      # конфигурация PostgreSQL FTS

    # --- Профиль / degradation (видимая деградация, не тихий fallback) ---
    allow_nonprod_embedding: bool = _env_bool("CARDIO_ALLOW_NONPROD_EMBEDDING", False)

    # --- Часовой пояс (ТЗ §5): бизнес-месяц в tz, timestamps в UTC ---
    business_timezone: str = os.getenv("CARDIO_TZ", "Europe/Moscow")

    # --- Лимиты (ТЗ §5) ---
    free_consultations_per_month: int = 3
    inactivity_timeout_minutes: int = 30

    # --- LLM (ТЗ §8): temperature 0.1–0.2, max 2000 токенов, до 2 повторов ---
    llm_model_id: str = os.getenv("LLM_MODEL_ID", "stub-cardio-llm-v1")
    llm_temperature: float = 0.15
    llm_max_output_tokens: int = 2000
    llm_max_retries: int = 2
    llm_streaming: bool = True
    llm_timeout_s: float = _env_float("LLM_TIMEOUT_S", 2.8)          # бюджет стадии LLM
    llm_provider_url: str = os.getenv("LLM_PROVIDER_URL", "")
    llm_provider_api_key: str = os.getenv("LLM_PROVIDER_API_KEY", "")
    prompt_version: str = "prompts-v1.0"

    # --- RAG (ТЗ §4) ---
    embedding_model_id: str = os.getenv("EMBEDDING_MODEL_ID", "demo-hashing-256")
    # Продакшн: text-embedding-3-large, 3072 измерения. Демо-энкодер — 256.
    embedding_dims: int = _env_int("EMBEDDING_DIMS", 256)
    embedding_batch_size: int = _env_int("EMBEDDING_BATCH_SIZE", 64)
    embedding_timeout_s: float = _env_float("EMBEDDING_TIMEOUT_S", 5.0)
    embedding_max_retries: int = _env_int("EMBEDDING_MAX_RETRIES", 3)
    embedding_backoff_base_s: float = _env_float("EMBEDDING_BACKOFF_BASE_S", 0.25)
    embedding_cache_size: int = _env_int("EMBEDDING_CACHE_SIZE", 20000)
    embedding_cache_ttl_s: int = _env_int("EMBEDDING_CACHE_TTL_S", 3600)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    chunk_size_tokens: int = 650            # 500–800
    chunk_overlap_tokens: int = 100
    chunk_min_tokens: int = 100             # границы 100–1000
    chunk_max_tokens: int = 1000
    vector_top_k: int = 10
    keyword_top_k: int = 10
    final_top_k: int = 5
    # 0.75 — стартовое значение ТЗ для text-embedding-3-large. Для встроенного
    # демо-энкодера порог откалиброван на seed-корпусе: 0.35 по fused-score.
    similarity_threshold: float = float(os.getenv("RAG_THRESHOLD", "0.35"))
    # Абсолютный порог релевантности по сырой cosine (гейт «found=false»):
    # откалиброван на демо-корпусе (on-topic ≥ 0.22, off-topic ≤ 0.16).
    # При переходе на text-embedding-3-large перекалибровать.
    relevance_floor: float = float(os.getenv("RAG_RELEVANCE_FLOOR", "0.20"))
    reranking_enabled: bool = True
    search_timeout_seconds: float = _env_float("RAG_SEARCH_TIMEOUT_S", 1.5)   # бюджет стадии RAG
    rag_gate_size: int = _env_int("RAG_GATE_SIZE", 120)                     # одновременные RAG-поиска
    rag_gate_wait_s: float = _env_float("RAG_GATE_WAIT_S", 0.5)

    # --- Тайм-ауты стадий сообщения (этап C; сумма ≤ 4.5 s p95-бюджет) ---
    safety_timeout_s: float = _env_float("SAFETY_TIMEOUT_S", 0.2)
    limit_timeout_s: float = _env_float("LIMIT_TIMEOUT_S", 0.5)
    reserve_timeout_s: float = _env_float("RESERVE_TIMEOUT_S", 0.5)

    # --- Backpressure / rate limiting (этап C, ADR-003) ---
    llm_gate_size: int = _env_int("LLM_GATE_SIZE", 200)
    llm_gate_wait_s: float = _env_float("LLM_GATE_WAIT_S", 0.5)
    max_inflight_requests: int = _env_int("MAX_INFLIGHT_REQUESTS", 700)     # > 500 in-flight цели
    rate_limit_per_user_rps: float = 2.0
    rate_limit_per_user_burst: int = 10
    rate_limit_per_ip_rps: float = 40.0
    rate_limit_per_ip_burst: int = 120

    # --- Документы (ТЗ §3 таблица ограничений) ---
    max_file_size_mb: int = 20
    max_pdf_pages: int = 50
    max_documents_per_consultation: int = 5
    max_total_size_mb: int = 50
    allowed_formats: tuple = ("pdf", "jpeg", "jpg", "png", "txt")
    forbidden_extensions: tuple = (  # архивы и исполняемые файлы не принимать
        "zip", "rar", "7z", "tar", "gz", "exe", "dll", "bat", "cmd", "sh", "js", "vbs", "msi", "docx",
    )
    staging_dir: str = os.getenv("CARDIO_STAGING_DIR", "/tmp/cardio-staging")

    # --- Безопасность (ТЗ §7) ---
    auth_mode: str = os.getenv("AUTH_MODE", "dev_header")   # dev_header | oidc
    billing_webhook_secret: str = os.getenv("BILLING_WEBHOOK_SECRET", "dev-secret-change-me")
    # Хранение данных (ТЗ §7 таблица сроков, проектные значения)
    document_retention_days: int = 30
    history_retention_days: int = 365
    retention_job_interval_s: int = _env_int("RETENTION_JOB_INTERVAL_S", 600)
    partition_autocreate_months: int = _env_int("PARTITION_AUTOCREATE_MONTHS", 3)
    maintenance_job_interval_s: int = _env_int("MAINTENANCE_JOB_INTERVAL_S", 3600)

    # --- Наблюдаемость ---
    metrics_enabled: bool = _env_bool("CARDIO_METRICS", True)
    log_level: str = _env_str("CARDIO_LOG_LEVEL", "INFO")

    # --- CTA: ссылки только из backend-конфигурации ---
    cta_links: dict = field(default_factory=lambda: {
        "subscription_url": "https://app.example.com/subscribe",
        "booking_url": "https://app.example.com/book-cardiologist",
        "support_url": "https://app.example.com/cardio-library",
    })

    # --- Экстренные номера (ТЗ §7): UK 999, EU 112; иначе нейтральная формулировка ---
    emergency_numbers: dict = field(default_factory=lambda: {"UK": "999", "EU": "112"})

    def emergency_number_for_region(self) -> str | None:
        return self.emergency_numbers.get(self.region.upper()) if self.region else None

    # ---------- Профиль окружения ----------
    @property
    def is_production(self) -> bool:
        return self.env in ("prod", "production", "staging")

    @property
    def using_memory_vector_backend(self) -> bool:
        return self.vector_backend == "memory"

    @property
    def using_memory_storage(self) -> bool:
        return self.storage_backend == "memory"

    def validate_profile(self) -> list[str]:
        """Явные нарушения профиля (прод). Пустой список = конфигурация валидна.

        Инвариант: прод-профиль не запускается с in-memory бэкендами — ошибка
        старта вместо тихой деградации (Definition of Done).
        """
        violations: list[str] = []
        if not self.is_production:
            return violations
        if self.vector_backend == "memory":
            violations.append("prod: vector_backend=memory запрещён — требуется VECTOR_BACKEND=pgvector")
        if self.storage_backend == "memory":
            violations.append("prod: storage_backend=memory запрещён — требуется STORAGE_BACKEND=postgres")
        if self.storage_backend == "postgres" and not self.database_url:
            violations.append("prod: STORAGE_BACKEND=postgres требует DATABASE_URL")
        if self.vector_backend == "pgvector" and not self.database_url:
            violations.append("prod: VECTOR_BACKEND=pgvector требует DATABASE_URL")
        if self.embedding_model_id.startswith("demo-hashing") and not self.allow_nonprod_embedding:
            violations.append(
                "prod: демо-эмбеддинги (demo-hashing) запрещены; задайте EMBEDDING_MODEL_ID "
                "прод-провайдера или явно CARDIO_ALLOW_NONPROD_EMBEDDING=1 (staging/load-тест)"
            )
        return violations


def load_settings() -> Settings:
    s = Settings()
    # Rate limiting по умолчанию зависит от профиля (ADR-003): prod/staging —
    # 2 rps / burst 10 на пользователя; dev/test — щедрые значения, чтобы
    # локальные сценарии не упирались в лимит (явно переопределяется env).
    if not s.is_production:
        s.rate_limit_per_user_rps = _env_float("RATE_LIMIT_PER_USER_RPS", 50.0)
        s.rate_limit_per_user_burst = _env_int("RATE_LIMIT_PER_USER_BURST", 500)
        s.rate_limit_per_ip_rps = _env_float("RATE_LIMIT_PER_IP_RPS", 200.0)
        s.rate_limit_per_ip_burst = _env_int("RATE_LIMIT_PER_IP_BURST", 2000)
    else:
        s.rate_limit_per_user_rps = _env_float("RATE_LIMIT_PER_USER_RPS", 2.0)
        s.rate_limit_per_user_burst = _env_int("RATE_LIMIT_PER_USER_BURST", 10)
        s.rate_limit_per_ip_rps = _env_float("RATE_LIMIT_PER_IP_RPS", 40.0)
        s.rate_limit_per_ip_burst = _env_int("RATE_LIMIT_PER_IP_BURST", 120)
    return s
