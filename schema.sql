-- ============================================================
-- Схема PostgreSQL 16 + pgvector, v2 (ТЗ §4, §5, §8 + этапы A/B)
-- Соответствует сущностям core/models.py и PgStorage (core/storage_pg.py).
--
-- Изменения v2 относительно MVP-поставки (см. docs/adr/ADR-002, ADR-004):
--   * id всех бизнес-таблиц TEXT (внешние идентичности OIDC/SaaS — строки,
--     как external_id; UUID-генерация остаётся на стороне приложения);
--   * messages / audit_events / mcp_calls — партиционированные по месяцу
--     (PK включает ключ партиционирования);
--   * knowledge_chunks/document_chunks: vector(${VECTOR_DIMS}), HNSW
--     (vector_cosine_ops) с параметрами m/ef_construction из Settings,
--     генерируемая колонка tsv + GIN для полнотекстовой ноги гибридного поиска;
--   * новые таблицы: idempotency_results, mcp_calls, reindex_checkpoints;
--   * продакшн-путь атомарного резерва: BEGIN; SELECT ... FOR UPDATE;
--     INSERT consultations/transactions/limits; COMMIT (core/storage_pg.py).
-- Файл идемпотентен (IF NOT EXISTS) и параметризуется через ${VECTOR_DIMS},
-- ${HNSW_M}, ${HNSW_EF_CONSTRUCTION}, ${FTS_CONFIG} — см. db/migrate.py.
-- ============================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------- Пользователи и сессии (ТЗ §8) ----------
CREATE TABLE IF NOT EXISTS users (
    id           TEXT PRIMARY KEY,
    external_id  TEXT UNIQUE NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    status       TEXT NOT NULL DEFAULT 'active',
    locale       TEXT NOT NULL DEFAULT 'ru',
    plan         TEXT NOT NULL DEFAULT 'free'          -- free | premium | expired | cancelled
);

CREATE TABLE IF NOT EXISTS consultation_sessions (
    id               TEXT PRIMARY KEY,
    user_id          TEXT NOT NULL REFERENCES users(id),
    direction        TEXT NOT NULL CHECK (direction IN ('ihd','blood_pressure','arrhythmia','heart_failure','other')),
    status           TEXT NOT NULL DEFAULT 'active',     -- active | completed | expired
    started_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at     TIMESTAMPTZ,
    charged          BOOLEAN NOT NULL DEFAULT FALSE,
    last_activity_at TIMESTAMPTZ,
    consultation_id  TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON consultation_sessions(user_id, started_at DESC);

-- ---------- Сообщения: партиционирование по месяцу (этап B) ----------
CREATE TABLE IF NOT EXISTS messages (
    id         TEXT NOT NULL,
    session_id TEXT NOT NULL REFERENCES consultation_sessions(id),
    role       TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
    content    TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- metadata: source_ids, chunk_ids, retrieval_scores, citations, model_id,
    -- prompt_version, trace_id (ТЗ §8). Полные медицинские запросы в технические
    -- логи не попадают.
    metadata   JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (id, created_at)
) PARTITION BY RANGE (created_at);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, created_at);

-- ---------- Лимиты и транзакции (ТЗ §5) ----------
CREATE TABLE IF NOT EXISTS user_consultation_limits (
    id             TEXT PRIMARY KEY,                    -- user_id:YYYY-MM (бизнес-тайзона)
    user_id        TEXT NOT NULL REFERENCES users(id),
    period_start   TIMESTAMPTZ NOT NULL,
    period_end     TIMESTAMPTZ NOT NULL,
    limit_total    INTEGER NOT NULL,
    unlimited      BOOLEAN NOT NULL DEFAULT FALSE,
    used_count     INTEGER NOT NULL DEFAULT 0,
    reserved_count INTEGER NOT NULL DEFAULT 0,
    plan_type      TEXT NOT NULL DEFAULT 'free',
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, period_start)
);
CREATE INDEX IF NOT EXISTS idx_limits_user ON user_consultation_limits(user_id);

CREATE TABLE IF NOT EXISTS consultation_transactions (
    transaction_id  TEXT PRIMARY KEY,
    consultation_id TEXT NOT NULL,
    user_id         TEXT NOT NULL REFERENCES users(id),
    operation       TEXT NOT NULL CHECK (operation IN ('RESERVE','CHARGE','RELEASE')),
    amount          INTEGER NOT NULL DEFAULT 0,
    idempotency_key TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (idempotency_key, operation)
);
CREATE INDEX IF NOT EXISTS idx_txn_consultation ON consultation_transactions(consultation_id);

CREATE TABLE IF NOT EXISTS consultations (
    id                TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL REFERENCES users(id),
    session_id        TEXT NOT NULL REFERENCES consultation_sessions(id),
    direction         TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'CREATED'
                      CHECK (status IN ('CREATED','LIMIT_CHECK','RESERVED','ACTIVE','COMPLETED','CHARGED','REJECTED','CANCELLED','EXPIRED')),
    idempotency_key   TEXT NOT NULL UNIQUE,
    reserved_at       TIMESTAMPTZ,
    charged_at        TIMESTAMPTZ,
    meaningful_answers INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_consultations_active ON consultations(user_id, session_id, status);

-- ---------- Кэш идемпотентных результатов (этап B) ----------
CREATE TABLE IF NOT EXISTS idempotency_results (
    key        TEXT PRIMARY KEY,
    result     JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------- Документы (ТЗ §3, §8) ----------
CREATE TABLE IF NOT EXISTS uploaded_documents (
    id            TEXT PRIMARY KEY,                     -- doc_id
    user_id       TEXT NOT NULL REFERENCES users(id),
    session_id    TEXT NOT NULL REFERENCES consultation_sessions(id),
    file_name     TEXT NOT NULL,
    mime_type     TEXT NOT NULL,
    storage_path  TEXT NOT NULL,                        -- приватное S3-compatible хранилище
    status        TEXT NOT NULL DEFAULT 'uploaded'
                  CHECK (status IN ('uploaded','scanning','processing','processed','failed','rejected','deleted')),
    pages_count   INTEGER NOT NULL DEFAULT 0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at    TIMESTAMPTZ,                          -- TTL (Settings.document_retention_days, 30 дней)
    extracted_text TEXT,                                -- шифрование at rest (AES-256)
    language      TEXT NOT NULL DEFAULT 'ru',
    size_bytes    BIGINT NOT NULL DEFAULT 0,
    warnings      JSONB NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_docs_session ON uploaded_documents(session_id);
CREATE INDEX IF NOT EXISTS idx_docs_expires ON uploaded_documents(expires_at) WHERE expires_at IS NOT NULL;

-- ---------- Knowledge RAG (ТЗ §4) ----------
CREATE TABLE IF NOT EXISTS knowledge_sources (
    source_id       TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    author          TEXT NOT NULL,
    published_at    DATE,
    updated_at      DATE,
    version         TEXT NOT NULL,
    language        TEXT NOT NULL,
    category        TEXT NOT NULL,
    url             TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft','approved','deprecated','archived')),
    next_review_at  DATE
);

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    chunk_id   TEXT PRIMARY KEY,
    source_id  TEXT NOT NULL REFERENCES knowledge_sources(source_id),
    direction  TEXT NOT NULL,
    language   TEXT NOT NULL,
    title      TEXT NOT NULL DEFAULT '',
    text       TEXT NOT NULL,
    page       INTEGER NOT NULL DEFAULT 1,
    embedding  vector(${VECTOR_DIMS}),                  -- text-embedding-3-large: 3072 (ТЗ §4)
    tsv        tsvector GENERATED ALWAYS AS
               (to_tsvector('${FTS_CONFIG}', coalesce(title, '') || ' ' || coalesce(text, ''))) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_kc_direction ON knowledge_chunks(direction, language);
CREATE INDEX IF NOT EXISTS idx_kc_tsv ON knowledge_chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS idx_kc_embedding ON knowledge_chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m=${HNSW_M}, ef_construction=${HNSW_EF_CONSTRUCTION});

-- ---------- Document RAG: изолированный контур (ТЗ §4) ----------
CREATE TABLE IF NOT EXISTS document_chunks (
    doc_chunk_id TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES uploaded_documents(id) ON DELETE CASCADE,
    user_id      TEXT NOT NULL REFERENCES users(id),    -- проверка владельца обязательна
    session_id   TEXT NOT NULL,
    text         TEXT NOT NULL,
    page         INTEGER NOT NULL,
    embedding    vector(${VECTOR_DIMS}),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_dc_doc ON document_chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_dc_owner ON document_chunks(user_id, doc_id);
CREATE INDEX IF NOT EXISTS idx_dc_embedding ON document_chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m=${HNSW_M}, ef_construction=${HNSW_EF_CONSTRUCTION});

-- ---------- Журналы (ТЗ §7, §8) ----------
CREATE TABLE IF NOT EXISTS rag_retrieval_logs (
    id          BIGSERIAL PRIMARY KEY,
    session_id  TEXT,
    query_hash  TEXT NOT NULL,                         -- не полный текст запроса (Data Minimization)
    rag_mode    TEXT NOT NULL CHECK (rag_mode IN ('knowledge','document')),
    source_ids  JSONB NOT NULL DEFAULT '[]',
    chunk_ids   JSONB NOT NULL DEFAULT '[]',
    top_score   REAL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_rag_logs_time ON rag_retrieval_logs(created_at);

-- audit_events: партиционирование по месяцу (этап B)
CREATE TABLE IF NOT EXISTS audit_events (
    event_id    TEXT NOT NULL,
    trace_id    TEXT NOT NULL,
    request_id  TEXT NOT NULL,
    timestamp   TIMESTAMPTZ NOT NULL DEFAULT now(),
    tool_name   TEXT NOT NULL,
    status      TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    user_id     TEXT,
    session_id  TEXT,
    error_code  TEXT,
    details     JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (event_id, timestamp)
) PARTITION BY RANGE (timestamp);
CREATE INDEX IF NOT EXISTS idx_audit_trace ON audit_events(trace_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_audit_tool ON audit_events(tool_name, timestamp DESC);

-- mcp_calls: операционный журнал MCP-вызовов (этап B, USE-метрики)
CREATE TABLE IF NOT EXISTS mcp_calls (
    id          BIGSERIAL NOT NULL,
    request_id  TEXT NOT NULL,
    trace_id    TEXT NOT NULL,
    tool_name   TEXT NOT NULL,
    status      TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    user_id     TEXT,
    session_id  TEXT,
    error_code  TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (id, created_at)
) PARTITION BY RANGE (created_at);
CREATE INDEX IF NOT EXISTS idx_mcp_calls_tool ON mcp_calls(tool_name, created_at);
CREATE INDEX IF NOT EXISTS idx_mcp_calls_user ON mcp_calls(user_id, created_at);

CREATE TABLE IF NOT EXISTS analytics_events (
    id         BIGSERIAL PRIMARY KEY,
    event      TEXT NOT NULL,                          -- только разрешённые события, без медтекстов
    props      JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------- Реиндексация корпуса (этап A, ADR-004) ----------
CREATE TABLE IF NOT EXISTS reindex_checkpoints (
    run_id       TEXT NOT NULL,
    scope        TEXT NOT NULL,                        -- knowledge | documents
    last_chunk_seq INTEGER NOT NULL DEFAULT 0,
    done_count   INTEGER NOT NULL DEFAULT 0,
    updated_count INTEGER NOT NULL DEFAULT 0,
    model_id     TEXT NOT NULL,
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    PRIMARY KEY (run_id, scope)
);

-- ---------- Подписки (ТЗ §5) ----------
CREATE TABLE IF NOT EXISTS subscriptions (
    user_id         TEXT PRIMARY KEY REFERENCES users(id),
    plan            TEXT NOT NULL DEFAULT 'free',
    active          BOOLEAN NOT NULL DEFAULT FALSE,
    subscription_id TEXT,
    activated_at    TIMESTAMPTZ,
    expires_at      TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS billing_webhook_events (
    event_id   TEXT PRIMARY KEY,                       -- уникальность: повтор не активирует подписку
    type       TEXT NOT NULL,
    user_id    TEXT NOT NULL,
    payload    JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------- Атомарное резервирование (ТЗ §5, §10; реализация: core/storage_pg.py) ----------
-- BEGIN;
--   INSERT INTO user_consultation_limits ... ON CONFLICT (id) DO NOTHING;
--   SELECT * FROM user_consultation_limits WHERE id = :pid FOR UPDATE;   -- сериализация per-user
--   -- проверка remaining = limit_total - used_count - reserved_count
--   INSERT INTO consultations ... (status='RESERVED');
--   UPDATE user_consultation_limits SET reserved_count = reserved_count + 1;
--   INSERT INTO consultation_transactions (operation='RESERVE', idempotency_key=:k);
--   INSERT INTO idempotency_results (key, result);
--   UPDATE consultation_sessions SET consultation_id = :cid;
-- COMMIT;
-- Идемпотентность: UNIQUE(idempotency_key, operation) + idempotency_results +
-- UNIQUE(idempotency_key) на consultations; повтор возвращает кэшированный результат.
