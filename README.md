# Cardio AI Assistant — Production hardening (LLM + MCP + двойной RAG)

Реализация по ТЗ «Разработка AI-бота — информационного кардиологического помощника
на базе LLM, RAG и MCP» (v1.0). Стек: Python 3.12, FastAPI (async), MCP,
PostgreSQL 16 + pgvector (HNSW + FTS), два изолированных RAG-контура.

**Статус: этапы 1–2 ТЗ + production hardening (этапы A–D) выполнены.**
Базовые 25 тестов (AC-01…AC-17) — без изменений и зелёные; добавлены pg-паритет,
конкурентность, ретеншн, fail-closed при отказе БД (реальное отключение), идемпотентная
переиндексация, backpressure/rate-limiting/наблюдаемость, load/soak-прогоны.
Принцип: только информационная поддержка — без диагнозов, лечения и клинических решений.

Профили:
- **dev/test** (по умолчанию): in-memory бэкенды, совместим с baseline-тестами;
  `/healthz` помечает degraded/non-production.
- **postgres/pgvector** (staging/prod): `STORAGE_BACKEND=postgres VECTOR_BACKEND=pgvector
  DATABASE_URL=...`; prod запрещает memory-бэкенды и demo-эмбеддинги на старте
  (fail-fast, без тихих откатов). Конфигурация — `deploy/.env.example`,
  топология — `deploy/docker-compose.yml` + `deploy/pgbouncer.ini`,
  расчёты — `docs/CAPACITY.md`, решения — `docs/adr/`.

## Быстрый старт

```bash
cd cardio-ai-mvp
pip install -r requirements.txt
python -m pytest tests/                 # 25 baseline + pg-тесты (AC, паритет, fail-closed, нагрузка)
# --- прод-профиль ---
python db/migrate.py --database-url "$DATABASE_URL" --dims 3072   # идемпотентная схема
python scripts/reindex_corpus.py --database-url "$DATABASE_URL" --source jsonl:/data/corpus.jsonl
uvicorn app.main:app --port 8000        # с CARDIO_ENV=prod + DATABASE_URL (deploy/.env.example)
# http://localhost:8000/healthz  http://localhost:8000/metrics
# --- нагрузочные прогоны (этап D) ---
python scripts/run_load_server.py --port 8800 &
locust -f loadtests/locustfile.py --headless -u 500 -r 50 --run-time 3m \
       --host http://127.0.0.1:8800 --csv loadtests/results/load
```

Минимальный сценарий:
```bash
# 1. Сессия: приветствие, дисклеймер, направления, лимит
curl -X POST localhost:8000/api/v1/sessions -H 'X-User-Id: user-1' \
     -H 'Content-Type: application/json' -d '{"direction":"blood_pressure"}'
# 2. Вопрос (safety → лимит → атомарный резерв → RAG → ответ с цитатами)
curl -X POST localhost:8000/api/v1/chat/message -H 'X-User-Id: user-1' \
     -H 'Content-Type: application/json' \
     -d '{"session_id":"<id>","message":"Что такое артериальная гипертензия?"}'
```

## Что реализовано полностью (по ТЗ)

| Раздел ТЗ | Реализация |
|---|---|
| §2 Архитектура MCP: 12 tools с контрактами | `mcp_server/` — реестр, JSON Schema валидация, request_id/trace_id, аудит каждого вызова, fail-closed |
| §3 Сценарии диалога | `app/orchestration/orchestrator.py` — вход/направления/смена/лимит/документы/завершение |
| §4 RAG: чанкинг, гибридный поиск, reranking, found=false | `rag/` — 500–800 токенов, перекрытие 100, Vector 10/Keyword 10/Итог 5, двойной гейт релевантности |
| §4 Отдельный Document RAG | `rag/rag_modules.py::DocumentRAG` — только doc_id после проверки владельца, страницы и цитаты |
| §5 Лимиты: 3/месяц, атомарный резерв, идемпотентность | `core/limits.py` — состояния CREATED→…→CHARGED, тайм-аут 30 мин, webhook-события |
| §6 CTA-логика и приоритеты | `core/cta.py` — персонализация направлений, critical без продаж, аналитика без медтекстов |
| §7 Безопасность: экстренные сценарии, injection, аудит | `core/safety.py` (5 критических сигналов, normal/warning/critical, fail-closed), санитайзер, маскирование |
| §8 Backend API | `app/api/routes.py` — все 11 эндпоинтов таблицы ТЗ + HMAC-webhook |
| §9 Критерии приёмки | `tests/` — AC-01…AC-17 автоматизированы |
| NFR-01…NFR-10 | см. `docs/QA_PLAN.md` (матрица покрытия) |

## Что является стабом для продакшена (осознанно, с интерфейсами под замену)

| Компонент | MVP-стаб | Продакшн-путь (ТЗ) |
|---|---|---|
| LLM | `StubCardioProvider` — детерминированный ответ из контекста | реальный провайдер: LLM_MODEL_ID, temperature 0.1–0.2, max 2000, streaming; контракт `LLMClient` не меняется (async `acomplete` добавлен) |
| Embeddings | HashingEmbedder (256, детерминированный; prod-профиль запрещает без явного флага) | text-embedding-3-large, 3072: OpenAICompatibleEmbedder (батчинг, ретраи, кэш sha256); переиндексация — `scripts/reindex_corpus.py` |
| Векторная БД | InMemoryVectorIndex (cosine) — только dev/тесты | **реализовано**: PgVectorIndex (asyncpg пул, HNSW m/ef_construction, per-session ef_search, фильтры doc_id/owner_id/source_type) + PgKeywordIndex (FTS); паритет тестами |
| Репозитории | MemoryStorage (потокобезопасный, dev) | **реализовано**: PgStorage — та же поверхность методов; атомарный резерв/списание/релиз в одной транзакции (SELECT … FOR UPDATE), идемпотентность |
| Ретеншн | — | **реализовано**: RetentionWorker (документы TTL 30 дней + аудит, audit-логи, staging), партиции по месяцу (messages/audit_events/mcp_calls) + PartitionMaintenance |
| OCR | приём изображений без извлечения текста (warning) | Tesseract / Azure Document Intelligence |
| Антивирус | сигнатурная проверка EICAR | ClamAV/VirusTotal в Document Workers |
| Auth | dev_header (`X-User-Id`) | OAuth 2.0 / OIDC; заглушка `auth_mode=oidc` не позволяет тихой деградации |
| MCP transport | JSON-RPC POST /mcp | официальный MCP Python SDK (Streamable HTTP с SSE) — обработчики переиспользуются |
| Rate limiter (multi-instance) | in-process token bucket | Redis-реализация того же интерфейса при N>1 инстансов (CAPACITY §9.7) |
| Seed-корпус | демо-фрагменты для калибровки порогов (`rag/seed.py`) | утверждённые медицинским экспертом источники через `scripts/reindex_corpus.py --source jsonl:` |

## Структура проекта

```
cardio-ai-mvp/
├── app/            Backend: config, auth, api/, orchestration/, llm/
├── core/           Домен: models, repositories, limits, safety, cta, audit, tracing, errors
├── mcp_server/     schemas (12 контрактов), registry (валидация+аудит), tools, transport (/mcp)
├── rag/            chunking, embeddings, vectorstore, retrieval (гибрид+rerank), knowledge/document RAG, seed
├── documents/      Document Service: валидация, PyMuPDF, антивирус-стаб, удаление
├── prompts/        system.md, cardio.md, document.md, safety.md (рус.)
├── tests/          baseline 25 (AC-01…AC-17) + pg-паритет/конкурентность/retention/fail-closed/этап C
├── db/             schema.sql v2 (партиции, HNSW, FTS) + migrate.py (идемпотентно)
├── rag/            + vectorstore (memory/pgvector), reindex (checkpoint/dry-run)
├── core/           + storage_pg, storage_async, sync_bridge, backpressure, ratelimit, jobs, metrics
├── loadtests/      locust-сценарий 500 VU (этап D)
├── scripts/        reindex_corpus, bench_db, run_load_server
├── deploy/         docker-compose (pgvector+pgBouncer+app), pgbouncer.ini, .env.example
└── docs/           ARCHITECTURE, CAPACITY, QA_PLAN, API, adr/ADR-001…005, reports/
```

## Конфигурация (ключевые значения по ТЗ)

| Параметр | Значение | Где |
|---|---|---|
| Лимит Free | 3 консультации / календарный месяц | `Settings.free_consultations_per_month` |
| Бизнес-тайзона | Europe/Moscow (timestamps UTC) | `Settings.business_timezone` |
| Тайм-аут неактивности | 30 минут | `Settings.inactivity_timeout_minutes` |
| LLM | temperature 0.15, max 2000 токенов, ≤2 повторов | `Settings.llm_*` |
| Чанки | 500–800 токенов, перекрытие 100, границы 100–1000 | `Settings.chunk_*` |
| Поиск | Vector 10 / Keyword 10 / Итог 5; threshold 0.75 (прод) / 0.35 (демо-калибровка) | `Settings.similarity_threshold`, `relevance_floor` |
| Документы | PDF/JPEG/PNG/TXT, ≤20 МБ, ≤50 стр., ≤5 шт., ≤50 МБ | `Settings.max_*` |
| Хранение документов | 30 дней после завершения консультации | `Settings.document_retention_days` |
| Экстренные номера | UK 999 / EU 112, иначе нейтральная формулировка | `Settings.emergency_numbers`, `region` |
| CTA-ссылки | только из backend-конфигурации | `Settings.cta_links` |

## Проверка критериев приёмки

```bash
python -m pytest tests/ -v
# 25 passed: AC-01…AC-17 (лимиты, RAG, документы, CTA, safety) + API/MCP/webhook/NFR
```

Ключевые свойства проверены тестами: атомарное резервирование при параллельных
запросах (AC-03), идемпотентность списаний (AC-04), исключение deprecated-источников
(AC-07), изоляция Document RAG (AC-09/11), запрет доступа к чужим документам с
аудитом (AC-10), приоритет safety над лимитом (AC-15), fail-closed при отказе
классификатора (AC-16), нейтрализация prompt injection (AC-17).

## Продакшн-чеклист до запуска (ТЗ §12, §10)

1. Утвердить у медицинского эксперта: источники, экстренные сигналы, промпты, 300 тестовых вопросов.
2. Юрист/DPO: страна запуска, UK GDPR / GDPR квалификация, PHI-политика, сроки хранения.
3. Выбрать LLM-провайдера (качество/приватность/регион обработки) и платёжную систему.
4. Заменить стабы (см. таблицу выше) и подключить PostgreSQL/pgvector по db/schema.sql.
5. Медицинская, юридическая и privacy-валидация до production — обязательна.

## Открытые вопросы ТЗ (§10), требующие решения заказчика

Страна запуска и юрисдикция; назначение практикующего кардиолога-редактора;
выбор LLM-провайдера; первый канал (Web Chat / Telegram); платёжный провайдер;
API клиники для записи; локализация экстренных номеров рынка запуска.
