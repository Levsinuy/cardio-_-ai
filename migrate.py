"""Идемпотентный мигратор схемы (этап B).

Применяет db/schema.sql (полностью IF NOT EXISTS) и инкременты из db/migrations/
в порядке имён, фиксируя применённые в schema_migrations. Параметры подстановки:
${VECTOR_DIMS}, ${HNSW_M}, ${HNSW_EF_CONSTRUCTION}, ${FTS_CONFIG}.
Повторный запуск не меняет схему (идемпотентность проверяется тестом).

Использование:
  python db/migrate.py --database-url postgresql://... [--dims 256] [--hnsw-m 16]
                       [--hnsw-ef-construction 64] [--fts-config russian]
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCHEMA_PATH = ROOT / "db" / "schema.sql"
MIGRATIONS_DIR = ROOT / "db" / "migrations"


PLACEHOLDERS = ("VECTOR_DIMS", "HNSW_M", "HNSW_EF_CONSTRUCTION", "FTS_CONFIG")


def substitute(sql: str, params: dict[str, str]) -> str:
    out = sql
    for key in PLACEHOLDERS:
        out = out.replace(f"${{{key}}}", params[key])
    return out


def render_schema(params: dict[str, str]) -> str:
    return substitute(SCHEMA_PATH.read_text(encoding="utf-8"), params)


async def migrate(database_url: str, params: dict[str, str]) -> dict:
    import asyncpg

    conn = await asyncpg.connect(database_url)
    applied: list[str] = []
    try:
        await conn.execute(
            """CREATE TABLE IF NOT EXISTS schema_migrations (
                   name TEXT PRIMARY KEY,
                   applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
               )"""
        )

        baseline = render_schema(params)
        await conn.execute(baseline)
        applied.append("schema.sql (baseline, IF NOT EXISTS)")

        await conn.execute(
            """INSERT INTO reindex_checkpoints (run_id, scope, model_id)
               VALUES ('bootstrap', 'knowledge', 'n/a') ON CONFLICT DO NOTHING"""
        )
        applied.append("bootstrap checkpoint row")

        if MIGRATIONS_DIR.exists():
            for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
                known = await conn.fetchval(
                    "SELECT 1 FROM schema_migrations WHERE name=$1", path.name
                )
                if known:
                    continue
                sql = substitute(path.read_text(encoding="utf-8"), params)
                async with conn.transaction():
                    await conn.execute(sql)
                    await conn.execute(
                        "INSERT INTO schema_migrations (name) VALUES ($1)", path.name
                    )
                applied.append(path.name)

        # Бутстрап партиций текущего и следующего месяца (полная автоматизация — core/jobs.py)
        from datetime import datetime

        month_partitions = []
        now = datetime.utcnow()
        for offset in (0, 1):
            y = now.year + (now.month - 1 + offset) // 12
            m = (now.month - 1 + offset) % 12 + 1
            ny = y + 1 if m == 12 else y
            nm = 1 if m == 12 else m + 1
            start = f"{y}-{m:02d}-01"
            end = f"{ny}-{nm:02d}-01"
            for table in ("messages", "audit_events", "mcp_calls"):
                name = f"{table}_{y}_{m:02d}"
                exists = await conn.fetchval("SELECT 1 FROM pg_class WHERE relname=$1", name)
                if not exists:
                    await conn.execute(
                        f"CREATE TABLE IF NOT EXISTS {name} PARTITION OF {table} FOR VALUES FROM ('{start}') TO ('{end}')"
                    )
                    month_partitions.append(name)
        return {"applied": applied, "partitions_created": month_partitions}
    finally:
        await conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Идемпотентная миграция схемы cardio-ai-mvp")
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--dims", type=int, default=3072)
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-construction", type=int, default=64)
    parser.add_argument("--fts-config", default="russian")
    args = parser.parse_args()

    params = {
        "VECTOR_DIMS": str(args.dims),
        "HNSW_M": str(args.hnsw_m),
        "HNSW_EF_CONSTRUCTION": str(args.hnsw_ef_construction),
        "FTS_CONFIG": args.fts_config,
    }
    result = asyncio.run(migrate(args.database_url, params))
    print(f"migrate OK: applied={result['applied']}")
    if result["partitions_created"]:
        print(f"partitions: {', '.join(result['partitions_created'])}")


if __name__ == "__main__":
    main()
