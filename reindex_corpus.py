#!/usr/bin/env python
"""CLI переиндексации корпуса (этап A, ADR-004).

Примеры:
  # dry-run демо-корпуса
  python scripts/reindex_corpus.py --database-url "$DATABASE_URL" --source demo --dry-run

  # реальная загрузка с checkpoint (возобновление при прерывании)
  python scripts/reindex_corpus.py --database-url "$DATABASE_URL" --source demo --run-id my-run

  # утверждённый корпус от медицинского эксперта (JSONL: sources + chunks)
  python scripts/reindex_corpus.py --database-url "$DATABASE_URL" \
      --source jsonl:/data/corpus.jsonl --batch-size 64

Отчёт печатается в stdout (JSON) и дополнительно сохраняется рядом с корпусом.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.embeddings import build_embedder, wrap_async_embedder  # noqa: E402
from rag.reindex import CorpusReindexer, verify_no_duplicates  # noqa: E402


async def main_async(args) -> None:
    from app.config import load_settings

    settings = load_settings()
    embedder = wrap_async_embedder(build_embedder(settings))
    reindexer = CorpusReindexer(
        args.database_url, embedder,
        dims=settings.embedding_dims, model_id=settings.embedding_model_id,
        batch_size=args.batch_size,
    )
    report = await reindexer.run(args.source, dry_run=args.dry_run, resume_run_id=args.run_id)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))

    if not args.dry_run:
        dup = await verify_no_duplicates(args.database_url, "knowledge")
        print(json.dumps({"verify_no_duplicates": dup}, ensure_ascii=False, indent=2))
        if dup["duplicates"]:
            raise SystemExit("FAIL: дубликаты после переиндексации")


def main() -> None:
    parser = argparse.ArgumentParser(description="Идемпотентная переиндексация корпуса в pgvector")
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL", ""))
    parser.add_argument("--source", default="demo", help="demo | jsonl:<path>")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id", default=None, help="checkpoint run_id для возобновления")
    args = parser.parse_args()
    if not args.database_url:
        raise SystemExit("Нужен --database-url или DATABASE_URL")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
