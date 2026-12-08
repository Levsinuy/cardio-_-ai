#!/usr/bin/env python
"""EXPLAIN-бенчмарк на целевых объёмах (этап B): 15k пользователей, 600k сообщений,
300k чанков pgvector. Генерирует синтетику через батчевый COPY (BytesIO), прогоняет
EXPLAIN ANALYZE горячих запросов и пишет отчёт docs/reports/explain_report.json.

Использование:
  python scripts/bench_db.py --database-url "$DATABASE_URL" [--users 15000]
      [--messages 600000] [--chunks 300000] [--dims 256]
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DIRECTIONS = ("ihd", "blood_pressure", "arrhythmia", "heart_failure", "other")
STATUS_ACTIVE = ("RESERVED", "ACTIVE")


def normalize_random(rng: random.Random, dims: int) -> list[float]:
    v = [rng.gauss(0, 1) for _ in range(dims)]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _w(buf: io.BytesIO, line: str) -> None:
    buf.write(line.encode("utf-8"))


async def generate(pg, users: int, messages: int, chunks: int, dims: int, sessions_per_user: int = 4):
    rng = random.Random(42)

    # users
    buf = io.BytesIO()
    for i in range(users):
        _w(buf, f"bench-user-{i}\tbench-ext-{i}\tactive\tru\tfree\n")
    buf.seek(0)
    await pg.copy_to_table("users", source=buf, columns=("id", "external_id", "status", "locale", "plan"))

    # sessions
    total_sessions = users * sessions_per_user
    buf = io.BytesIO()
    for i in range(total_sessions):
        uid = f"bench-user-{i % users}"
        _w(buf, f"bench-sess-{i}\t{uid}\t{DIRECTIONS[i % len(DIRECTIONS)]}\tactive\t"
                f"{datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i % 8000)}\t"
                f"{datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i % 8000, minutes=30)}\tf\n")
    buf.seek(0)
    await pg.copy_to_table(
        "consultation_sessions", source=buf,
        columns=("id", "user_id", "direction", "status", "started_at", "last_activity_at", "charged"),
    )

    # messages (партиционированная таблица; COPY в partitioned root допустим)
    buf = io.BytesIO()
    base = datetime.now(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    for i in range(messages):
        sid = f"bench-sess-{rng.randrange(total_sessions)}"
        ts = base + timedelta(seconds=i / 3)
        _w(buf, f"bench-msg-{i}\t{sid}\t{'user' if i % 2 == 0 else 'assistant'}\t"
                f"Вопрос пользователя номер {i} о кардиологии.\t{ts.isoformat()}\t{{}}\n")
    buf.seek(0)
    await pg.copy_to_table(
        "messages", source=buf, columns=("id", "session_id", "role", "content", "created_at", "metadata")
    )

    # limit periods
    buf = io.BytesIO()
    for i in range(users):
        uid = f"bench-user-{i}"
        _w(buf, f"{uid}:2026-12\t{uid}\t2026-12-01T00:00:00+00:00\t2027-01-01T00:00:00+00:00\t"
                f"3\tf\t{rng.randrange(4)}\t0\tfree\t{datetime.now(timezone.utc).isoformat()}\n")
    buf.seek(0)
    await pg.copy_to_table(
        "user_consultation_limits", source=buf,
        columns=("id", "user_id", "period_start", "period_end", "limit_total", "unlimited",
                 "used_count", "reserved_count", "plan_type", "updated_at"),
    )

    # consultations (активные — для плана поиска активной консультации)
    buf = io.BytesIO()
    for i in range(users):
        uid = f"bench-user-{i}"
        _w(buf, f"bench-cons-{i}\t{uid}\tbench-sess-{i * sessions_per_user}\t"
                f"{DIRECTIONS[i % len(DIRECTIONS)]}\t{STATUS_ACTIVE[i % 2]}\t"
                f"idem-bench-{i}\t{datetime.now(timezone.utc).isoformat()}\t\\N\t1\n")
    buf.seek(0)
    await pg.copy_to_table(
        "consultations", source=buf,
        columns=("id", "user_id", "session_id", "direction", "status", "idempotency_key",
                 "reserved_at", "charged_at", "meaningful_answers"),
    )

    # knowledge sources
    src_buf = io.BytesIO()
    n_sources = max(1, chunks // 60)
    for i in range(n_sources):
        _w(src_buf, f"bench-src-{i}\tДемо источник {i}\tБенчмарк\t2025-01-01\t2025-06-01\t1.0\tru\t"
                    f"справочник\tinternal://bench/{i}\tapproved\t2026-06-01\n")
    src_buf.seek(0)
    await pg.copy_to_table(
        "knowledge_sources", source=src_buf,
        columns=("source_id", "title", "author", "published_at", "updated_at", "version",
                 "language", "category", "url", "status", "next_review_at"),
    )

    # knowledge chunks с векторами (300k × dims): батчевый COPY — буфер ограничен памятью
    BATCH = 20000
    for start in range(0, chunks, BATCH):
        vec_buf = io.BytesIO()
        for i in range(start, min(start + BATCH, chunks)):
            sid = f"bench-src-{i // 60}"
            direction = DIRECTIONS[i % len(DIRECTIONS)]
            vec = normalize_random(rng, dims)
            text = f"Демонстрационный чанк {i}: информационные материалы о кардиологии, направление {direction}."
            _w(vec_buf, f"bench-kc-{i}\t{sid}\t{direction}\tru\tDemo chunk {i}\t{text}\t"
                        f"{i % 3 + 1}\t[{','.join(f'{x:.4f}' for x in vec)}]\n")
        vec_buf.seek(0)
        await pg.copy_to_table(
            "knowledge_chunks", source=vec_buf,
            columns=("chunk_id", "source_id", "direction", "language", "title", "text", "page", "embedding"),
        )


EXPLAIN_QUERIES = {
    "messages_by_session": (
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT id, role, content, created_at, metadata "
        "FROM messages WHERE session_id = 'bench-sess-100' ORDER BY created_at, id"
    ),
    "limits_for_update": (
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT * FROM user_consultation_limits "
        "WHERE id = 'bench-user-123:2026-12' FOR UPDATE"
    ),
    "active_consultation": (
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT * FROM consultations "
        "WHERE user_id = 'bench-user-500' AND session_id = 'bench-sess-2000' "
        "AND status IN ('RESERVED','ACTIVE') ORDER BY reserved_at LIMIT 1"
    ),
    "doc_chunks_by_doc": (
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT doc_chunk_id, text, page, "
        "1 - (embedding <=> $1::vector) AS score FROM document_chunks "
        "WHERE doc_id = 'bench-doc-1' AND user_id = 'bench-user-1' "
        "ORDER BY embedding <=> $1::vector LIMIT 10"
    ),
}


async def run_bench(url: str, users: int, messages: int, chunks: int, dims: int) -> dict:
    import asyncpg

    conn = await asyncpg.connect(url)
    report: dict = {
        "scale": {"users": users, "messages": messages, "knowledge_chunks": chunks, "dims": dims},
        "steps": {},
    }

    t0 = time.monotonic()
    await conn.execute(
        """DELETE FROM document_chunks; DELETE FROM uploaded_documents;
           DELETE FROM idempotency_results; DELETE FROM consultation_transactions;
           DELETE FROM consultations; DELETE FROM messages; DELETE FROM consultation_sessions;
           DELETE FROM user_consultation_limits; DELETE FROM knowledge_chunks;
           DELETE FROM knowledge_sources; DELETE FROM users;"""
    )
    report["steps"]["cleanup_s"] = round(time.monotonic() - t0, 2)

    t0 = time.monotonic()
    await generate(conn, users, messages, chunks, dims)
    report["steps"]["generate_copy_s"] = round(time.monotonic() - t0, 2)

    # ---- объёмы таблиц: контроль, что COPY применился (fail loudly иначе) ----
    counts = {}
    for table in ("users", "consultation_sessions", "messages", "user_consultation_limits",
                  "consultations", "knowledge_chunks"):
        counts[table] = await conn.fetchval(f"SELECT count(*) FROM {table}")
    report["row_counts"] = counts
    for table, expected in (("users", users), ("messages", messages), ("knowledge_chunks", chunks)):
        if counts.get(table) != expected:
            raise RuntimeError(f"COPY не применился: {table} = {counts.get(table)}, ожидалось {expected}")

    # HNSW-индекс строится ПОСЛЕ bulk-load (как в проде: переиндексация → CREATE INDEX)
    t0 = time.monotonic()
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_kc_embedding_bench ON knowledge_chunks "
        "USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64)"
    )
    report["steps"]["hnsw_build_s"] = round(time.monotonic() - t0, 2)

    # ---- pgvector: латентность поиска top-10 ----
    rng = random.Random(7)
    latencies = []
    for _ in range(20):
        vec = normalize_random(rng, dims)
        vec_str = "[" + ",".join(f"{x:.4f}" for x in vec) + "]"
        t0 = time.monotonic()
        rows = await conn.fetch(
            """SELECT chunk_id, source_id, direction, language, title, text, page,
               1 - (embedding <=> $1::vector) AS score
               FROM knowledge_chunks WHERE direction='blood_pressure'
               ORDER BY embedding <=> $1::vector LIMIT 10""",
            vec_str,
        )
        latencies.append(time.monotonic() - t0)
        assert rows, "pgvector-поиск должен возвращать чанки"
    latencies.sort()
    report["pgvector_search"] = {
        "n": 20, "filter": "direction=blood_pressure", "top_k": 10,
        "p50_ms": round(latencies[10] * 1000, 1), "p95_ms": round(latencies[18] * 1000, 1),
        "max_ms": round(latencies[-1] * 1000, 1),
    }

    # ---- EXPLAIN ANALYZE горячих запросов ----
    rng2 = random.Random(11)
    vec = normalize_random(rng2, dims)
    vec_str = "[" + ",".join(f"{x:.4f}" for x in vec) + "]"
    await conn.execute(
        "INSERT INTO users (id, external_id) VALUES ('bench-user-1','e1') ON CONFLICT DO NOTHING"
    )
    await conn.execute(
        """INSERT INTO consultation_sessions (id, user_id, direction)
           VALUES ('bench-doc-sess-1','bench-user-1','other') ON CONFLICT DO NOTHING"""
    )
    await conn.execute(
        """INSERT INTO uploaded_documents (id, user_id, session_id, file_name, mime_type, storage_path, status)
           VALUES ('bench-doc-1','bench-user-1','bench-doc-sess-1','a.pdf','application/pdf','private://a','processed')
           ON CONFLICT DO NOTHING"""
    )
    doc_rows = []
    for k in range(40):
        v = normalize_random(rng2, dims)
        doc_rows.append((f"bench-doc-1-c{k:03d}", "bench-doc-1", "bench-user-1",
                         "bench-doc-sess-1", f"Документ чанк {k}", 1,
                         "[" + ",".join(f"{x:.4f}" for x in v) + "]"))
    await conn.executemany(
        """INSERT INTO document_chunks
           (doc_chunk_id, doc_id, user_id, session_id, text, page, embedding)
           VALUES ($1,$2,$3,$4,$5,$6,$7::vector) ON CONFLICT (doc_chunk_id) DO NOTHING""",
        doc_rows,
    )
    t0 = time.monotonic()
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_dc_embedding_bench ON document_chunks "
        "USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64)"
    )
    report["steps"]["hnsw_build_doc_s"] = round(time.monotonic() - t0, 2)

    explains = {}
    for name, sql in EXPLAIN_QUERIES.items():
        if name == "doc_chunks_by_doc":
            plan = await conn.fetchval(sql, vec_str)
        else:
            plan = await conn.fetchval(sql)
        data = json.loads(plan) if isinstance(plan, str) else plan
        explains[name] = {
            "execution_time_ms": data[0]["Execution Time"],
            "planning_time_ms": data[0]["Planning Time"],
        }
    report["explain_analyze"] = explains

    # ---- партиции ----
    parts = await conn.fetch(
        "SELECT c.relname FROM pg_class c JOIN pg_inherits i ON i.inhrelid = c.oid "
        "WHERE i.inhparent = 'messages'::regclass"
    )
    report["messages_partitions"] = [r["relname"] for r in parts]

    await conn.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--users", type=int, default=15000)
    parser.add_argument("--messages", type=int, default=600000)
    parser.add_argument("--chunks", type=int, default=300000)
    parser.add_argument("--dims", type=int, default=256)
    parser.add_argument("--output", default=str(ROOT / "docs" / "reports" / "explain_report.json"))
    args = parser.parse_args()

    report = asyncio.run(run_bench(args.database_url, args.users, args.messages, args.chunks, args.dims))
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
