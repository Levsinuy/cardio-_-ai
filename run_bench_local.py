#!/usr/bin/env python
"""Локальный запуск EXPLAIN-бенчмарка: поднимает собственный PostgreSQL (pgserver),
применяет миграции, генерирует синтетику 15k/600k/300k и пишет отчёт.

Один процесс владеет сервером — pgserver корректно останавливает PostgreSQL на выходе.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pgserver


def main() -> None:
    data_dir = tempfile.mkdtemp(prefix="benchpg-")
    db = pgserver.get_server(data_dir)
    url = db.get_uri()
    print(f"bench server: {url}")

    from db.migrate import migrate

    params = {"VECTOR_DIMS": "256", "HNSW_M": "16", "HNSW_EF_CONSTRUCTION": "64", "FTS_CONFIG": "russian"}
    asyncio.run(migrate(url, params))

    from scripts.bench_db import run_bench
    import json
    from datetime import datetime, timezone

    report = asyncio.run(run_bench(url, users=15000, messages=600000, chunks=300000, dims=256))
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    out = ROOT / "docs" / "reports" / "explain_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
