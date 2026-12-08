"""PostgreSQL-репозитории под контракт MemoryStorage (этап B, ADR-002).

Тот же набор методов, что и у core/repositories.py::MemoryStorage (async):
users, sessions, messages, consultations, лимиты, документы, knowledge,
подписки, webhook-idempotency, ретеншн. Пул asyncpg (Settings.db_pool_min/max).

Атомарность лимитов: reserve/log/release выполняются В ОДНОЙ SQL-транзакции:
  SELECT ... FROM user_consultation_limits WHERE id=$1 FOR UPDATE;  -- сериализация per-user
  -- проверка remaining / статуса консультации
  INSERT consultations ...; UPDATE limits; INSERT consultation_transactions;
  COMMIT;
Идемпотентность: UNIQUE(idempotency_key, operation) на транзакциях + таблица
idempotency_results (кэш результата) + UNIQUE idempotency_key/consultations.
Семантика AC-03/AC-04 идентична memory-профилю; блокировка на строке лимита
сериализует только одного пользователя — общий throughput не страдает.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import asyncpg

from .errors import ErrorCode, MCPError
from .models import (
    Consultation, ConsultationSession, ConsultationStatus, DocumentChunk, KnowledgeChunk,
    KnowledgeSource, LimitPeriod, Message, Subscription, Transaction, UploadedDocument, User,
)
from .repositories import utcnow


def _ts_or_now(v):
    if v is None:
        return utcnow()
    if isinstance(v, datetime):
        return v
    return datetime.fromisoformat(str(v))


def _pg_date(v):
    """asyncpg требует date для DATE-колонок; KnowledgeSource хранит строки ISO."""
    if v in (None, ""):
        return None
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v)[:10])


def _json(v) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


def _parse_json(v):
    return json.loads(v) if v else {}


class PgStorage:
    def __init__(self, database_url: str, *, pool_min: int = 4, pool_max: int = 32,
                 command_timeout_s: float = 5.0, pool=None) -> None:
        self._database_url = database_url
        self._pool_min = pool_min
        self._pool_max = pool_max
        self._command_timeout_s = command_timeout_s
        self._pool: asyncpg.Pool | None = pool
        self._own_pool = pool is None

    # ---------- Жизненный цикл ----------
    async def init(self) -> None:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                self._database_url,
                min_size=self._pool_min,
                max_size=self._pool_max,
                command_timeout=self._command_timeout_s,
            )
        await self._pool.execute("SELECT 1")

    async def close(self) -> None:
        if self._pool is not None and self._own_pool:
            await self._pool.close()
            self._pool = None

    @property
    def supports_atomic_limits(self) -> bool:
        return True

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("PgStorage не инициализирован: await init() перед использованием")
        return self._pool

    def pool_stats(self) -> dict:
        if self._pool is None:
            return {"size": 0, "idle": 0, "max": self._pool_max}
        return {
            "size": self._pool.get_size(),
            "idle": self._pool.get_idle_size(),
            "max": self._pool_max,
        }

    async def healthcheck(self) -> dict:
        assert self._pool is not None, "PgStorage не инициализирован (init не вызван)"
        await self._pool.execute("SELECT 1")
        return {"backend": "postgres", "status": "ok"}

    # ---------- Пользователи ----------
    async def ensure_user(self, user_id: str, external_id: str = "") -> User:
        await self._pool.execute(
            "INSERT INTO users (id, external_id) VALUES ($1, $2) ON CONFLICT (id) DO NOTHING",
            user_id, external_id or user_id,
        )
        return await self.get_user(user_id)

    async def get_user(self, user_id: str) -> User:
        row = await self._pool.fetchrow("SELECT * FROM users WHERE id=$1", user_id)
        if row is None:
            raise MCPError(ErrorCode.USER_NOT_FOUND, f"Пользователь {user_id} не найден", 404)
        return User(
            id=row["id"], external_id=row["external_id"], created_at=row["created_at"],
            status=row["status"], locale=row["locale"], plan=row["plan"],
        )

    async def save_user(self, user: User) -> None:
        await self._pool.execute(
            "UPDATE users SET plan=$2, status=$3, locale=$4 WHERE id=$1",
            user.id, user.plan, user.status, user.locale,
        )

    # ---------- Сессии ----------
    async def create_session(self, session: ConsultationSession) -> ConsultationSession:
        await self._pool.execute(
            """INSERT INTO consultation_sessions
               (id, user_id, direction, status, started_at, last_activity_at, charged)
               VALUES ($1,$2,$3,$4,$5,$6,$7)""",
            session.id, session.user_id, session.direction, session.status,
            session.started_at or utcnow(), session.last_activity_at or utcnow(), session.charged,
        )
        return session

    async def get_session(self, session_id: str) -> ConsultationSession:
        row = await self._pool.fetchrow("SELECT * FROM consultation_sessions WHERE id=$1", session_id)
        if row is None:
            raise MCPError(ErrorCode.SESSION_NOT_FOUND, f"Сессия {session_id} не найдена", 404)
        return ConsultationSession(
            id=row["id"], user_id=row["user_id"], direction=row["direction"], status=row["status"],
            started_at=row["started_at"], completed_at=row["completed_at"], charged=row["charged"],
            last_activity_at=row["last_activity_at"], consultation_id=row["consultation_id"],
        )

    async def save_session(self, session: ConsultationSession) -> None:
        await self._pool.execute(
            """UPDATE consultation_sessions SET status=$2, completed_at=$3, charged=$4,
               last_activity_at=$5, consultation_id=$6, direction=$7 WHERE id=$1""",
            session.id, session.status, session.completed_at, session.charged,
            session.last_activity_at, session.consultation_id, session.direction,
        )

    # ---------- Сообщения (партиционированная таблица, этап B) ----------
    async def add_message(self, message: Message) -> Message:
        await self._pool.execute(
            """INSERT INTO messages (id, session_id, role, content, created_at, metadata)
               VALUES ($1,$2,$3,$4,$5,$6::jsonb)""",
            message.id, message.session_id, message.role, message.content,
            message.created_at or utcnow(), _json(message.metadata or {}),
        )
        return message

    async def get_messages(self, session_id: str) -> list[Message]:
        rows = await self._pool.fetch(
            "SELECT * FROM messages WHERE session_id=$1 ORDER BY created_at, id",
            session_id,
        )
        return [
            Message(
                id=r["id"], session_id=r["session_id"], role=r["role"], content=r["content"],
                created_at=r["created_at"], metadata=_parse_json(r["metadata"]),
            )
            for r in rows
        ]

    # ---------- Консультации ----------
    async def add_consultation(self, consultation: Consultation) -> Consultation:
        await self._pool.execute(
            """INSERT INTO consultations
               (id, user_id, session_id, direction, status, idempotency_key, reserved_at,
                meaningful_answers)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8)""",
            consultation.id, consultation.user_id, consultation.session_id, consultation.direction,
            consultation.status, consultation.idempotency_key, consultation.reserved_at,
            consultation.meaningful_answers,
        )
        return consultation

    async def get_consultation(self, consultation_id: str) -> Consultation | None:
        row = await self._pool.fetchrow("SELECT * FROM consultations WHERE id=$1", consultation_id)
        if row is None:
            return None
        return self._consultation_from_row(row)

    @staticmethod
    def _consultation_from_row(row) -> Consultation:
        return Consultation(
            id=row["id"], user_id=row["user_id"], session_id=row["session_id"],
            direction=row["direction"], status=row["status"],
            idempotency_key=row["idempotency_key"], reserved_at=row["reserved_at"],
            charged_at=row["charged_at"], meaningful_answers=row["meaningful_answers"],
        )

    async def find_active_consultation(self, user_id: str, session_id: str) -> Consultation | None:
        row = await self._pool.fetchrow(
            """SELECT * FROM consultations WHERE user_id=$1 AND session_id=$2
               AND status IN ('RESERVED','ACTIVE') ORDER BY reserved_at LIMIT 1""",
            user_id, session_id,
        )
        return self._consultation_from_row(row) if row else None

    async def save_consultation(self, consultation: Consultation) -> None:
        await self._pool.execute(
            """UPDATE consultations SET status=$2, reserved_at=$3, charged_at=$4,
               meaningful_answers=$5 WHERE id=$1""",
            consultation.id, consultation.status, consultation.reserved_at,
            consultation.charged_at, consultation.meaningful_answers,
        )

    # ---------- Лимиты ----------
    async def get_or_create_period(self, user_id: str, period_start: datetime, period_end: datetime,
                                   limit_total: int, plan_type: str) -> LimitPeriod:
        pid = f"{user_id}:{period_start:%Y-%m}"
        await self._pool.execute(
            """INSERT INTO user_consultation_limits
               (id, user_id, period_start, period_end, limit_total, plan_type)
               VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT (id) DO NOTHING""",
            pid, user_id, period_start, period_end, limit_total, plan_type,
        )
        row = await self._pool.fetchrow("SELECT * FROM user_consultation_limits WHERE id=$1", pid)
        return LimitPeriod(
            id=row["id"], user_id=row["user_id"], period_start=row["period_start"],
            period_end=row["period_end"], limit_total=row["limit_total"],
            used_count=row["used_count"], reserved_count=row["reserved_count"],
            plan_type=row["plan_type"], updated_at=row["updated_at"],
        )

    async def save_period(self, period: LimitPeriod) -> None:
        await self._pool.execute(
            """UPDATE user_consultation_limits SET used_count=$2, reserved_count=$3,
               plan_type=$4, updated_at=now() WHERE id=$1""",
            period.id, period.used_count, period.reserved_count, period.plan_type,
        )

    async def add_transaction(self, txn: Transaction) -> Transaction:
        await self._pool.execute(
            """INSERT INTO consultation_transactions
               (transaction_id, consultation_id, user_id, operation, amount, idempotency_key, created_at)
               VALUES ($1,$2,$3,$4,$5,$6,$7)""",
            txn.transaction_id, txn.consultation_id, txn.user_id, txn.operation,
            txn.amount, txn.idempotency_key, txn.created_at,
        )
        return txn

    # ---------- Idempotency ----------
    async def get_idempotent(self, idem_key: str) -> dict | None:
        row = await self._pool.fetchrow(
            "SELECT result FROM idempotency_results WHERE key=$1", idem_key
        )
        return _parse_json(row["result"]) if row else None

    async def put_idempotent(self, idem_key: str, result: dict) -> None:
        await self._pool.execute(
            """INSERT INTO idempotency_results (key, result) VALUES ($1, $2::jsonb)
               ON CONFLICT (key) DO NOTHING""",
            idem_key, _json(result),
        )

    # ---------- Атомарный резерв (одна транзакция, AC-03) ----------
    async def reserve_consultation_atomic(self, *, user_id: str, session_id: str,
                                          idempotency_key: str, period_start: datetime,
                                          period_end: datetime, limit_total: int,
                                          unlimited: bool, plan_type: str) -> dict:
        pid = f"{user_id}:{period_start:%Y-%m}"
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                cached = await conn.fetchrow(
                    "SELECT result FROM idempotency_results WHERE key=$1", idempotency_key
                ) if idempotency_key else None
                if cached:
                    return _parse_json(cached["result"])

                session = await conn.fetchrow(
                    "SELECT direction FROM consultation_sessions WHERE id=$1", session_id
                )
                if session is None:
                    raise MCPError(ErrorCode.SESSION_NOT_FOUND, f"Сессия {session_id} не найдена", 404)
                # Повторная проверка после ожидания блокировок: паритет с memory-семантикой
                cached = await conn.fetchrow(
                    "SELECT result FROM idempotency_results WHERE key=$1", idempotency_key
                ) if idempotency_key else None
                if cached:
                    return _parse_json(cached["result"])

                existing = await conn.fetchrow(
                    """SELECT id FROM consultations WHERE user_id=$1 AND session_id=$2
                       AND status IN ('RESERVED','ACTIVE') LIMIT 1 FOR UPDATE""",
                    user_id, session_id,
                )
                if existing is not None:
                    raise MCPError(
                        ErrorCode.ALREADY_RESERVED,
                        f"В сессии уже есть активная консультация {existing['id']}; присоединяйтесь к ней",
                        409,
                    )

                await conn.execute(
                    """INSERT INTO user_consultation_limits
                       (id, user_id, period_start, period_end, limit_total, plan_type)
                       VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT (id) DO NOTHING""",
                    pid, user_id, period_start, period_end, limit_total, plan_type,
                )
                period = await conn.fetchrow(
                    "SELECT * FROM user_consultation_limits WHERE id=$1 FOR UPDATE", pid
                )
                remaining = None if unlimited else max(
                    0, period["limit_total"] - period["used_count"] - period["reserved_count"]
                )
                if not unlimited and remaining <= 0:
                    raise MCPError(
                        ErrorCode.LIMIT_EXCEEDED,
                        "Лимит консультаций на календарный месяц исчерпан",
                        402,
                    )

                consultation_id = f"cons_{await self._new_uuid(conn)}"
                await conn.execute(
                    """INSERT INTO consultations
                       (id, user_id, session_id, direction, status, idempotency_key, reserved_at)
                       VALUES ($1,$2,$3,$4,'RESERVED',$5,now())""",
                    consultation_id, user_id, session_id, session["direction"],
                    idempotency_key or consultation_id,
                )
                if not unlimited:
                    await conn.execute(
                        "UPDATE user_consultation_limits SET reserved_count=reserved_count+1, updated_at=now() WHERE id=$1",
                        pid,
                    )
                await conn.execute(
                    """INSERT INTO consultation_transactions
                       (transaction_id, consultation_id, user_id, operation, amount, idempotency_key)
                       VALUES ($1,$2,$3,'RESERVE',0,$4)""",
                    f"txn_{await self._new_uuid(conn)}", consultation_id, user_id,
                    idempotency_key or consultation_id,
                )
                await conn.execute(
                    "UPDATE consultation_sessions SET consultation_id=$2 WHERE id=$1",
                    session_id, consultation_id,
                )
                result = {"reservation_id": consultation_id, "status": ConsultationStatus.RESERVED, "remaining": remaining}
                if idempotency_key:
                    await conn.execute(
                        "INSERT INTO idempotency_results (key, result) VALUES ($1, $2::jsonb) ON CONFLICT (key) DO NOTHING",
                        idempotency_key, _json(result),
                    )
                return result

    # ---------- Атомарное списание (одна транзакция, AC-04) ----------
    async def log_consultation_atomic(self, *, user_id: str, consultation_id: str,
                                      idempotency_key: str, session_id: str, direction: str,
                                      period_start: datetime, period_end: datetime,
                                      limit_total: int, unlimited: bool, plan_type: str) -> dict:
        pid = f"{user_id}:{period_start:%Y-%m}"
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                cached = await conn.fetchrow(
                    "SELECT result FROM idempotency_results WHERE key=$1", idempotency_key
                )
                if cached:
                    return _parse_json(cached["result"])

                consultation = await conn.fetchrow(
                    "SELECT * FROM consultations WHERE id=$1 FOR UPDATE", consultation_id
                )
                if consultation is None or consultation["user_id"] != user_id:
                    raise MCPError(ErrorCode.INVALID_REQUEST, "Консультация не найдена", 404)
                # Повторная проверка после захвата блокировки консультации: конкурентные
                # повторы с тем же ключом возвращают кэшированный результат (AC-04)
                cached = await conn.fetchrow(
                    "SELECT result FROM idempotency_results WHERE key=$1", idempotency_key
                )
                if cached:
                    return _parse_json(cached["result"])
                if consultation["status"] == ConsultationStatus.CHARGED or consultation["charged_at"]:
                    raise MCPError(
                        ErrorCode.CONSULTATION_ALREADY_LOGGED,
                        "Консультация уже учтена; повторное списание запрещено (AC-04)",
                        409,
                    )
                if consultation["status"] not in ("RESERVED", "ACTIVE", "COMPLETED"):
                    raise MCPError(
                        ErrorCode.LIMIT_EXCEEDED,
                        f"Списание невозможно: статус {consultation['status']}",
                        409,
                    )

                await conn.execute(
                    """INSERT INTO user_consultation_limits
                       (id, user_id, period_start, period_end, limit_total, plan_type)
                       VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT (id) DO NOTHING""",
                    pid, user_id, period_start, period_end, limit_total, plan_type,
                )
                period = await conn.fetchrow(
                    "SELECT * FROM user_consultation_limits WHERE id=$1 FOR UPDATE", pid
                )
                await conn.execute(
                    """UPDATE user_consultation_limits SET
                       used_count=used_count+1,
                       reserved_count=GREATEST(reserved_count-1, 0),
                       updated_at=now() WHERE id=$1""",
                    pid,
                )
                await conn.execute(
                    "UPDATE consultations SET status='CHARGED', charged_at=now() WHERE id=$1",
                    consultation_id,
                )
                await conn.execute(
                    """UPDATE consultation_sessions SET charged=TRUE, consultation_id=NULL,
                       status='completed', completed_at=now() WHERE id=$1""",
                    session_id or consultation["session_id"],
                )
                await conn.execute(
                    """INSERT INTO consultation_transactions
                       (transaction_id, consultation_id, user_id, operation, amount, idempotency_key)
                       VALUES ($1,$2,$3,'CHARGE',1,$4)""",
                    f"txn_{await self._new_uuid(conn)}", consultation_id, user_id, idempotency_key,
                )
                used = period["used_count"] + 1
                reserved = max(period["reserved_count"] - 1, 0)
                remaining = None if unlimited else max(0, period["limit_total"] - used - reserved)
                logged_at = utcnow().isoformat()
                result = {
                    "consultation_id": consultation_id,
                    "status": ConsultationStatus.CHARGED,
                    "charged": True,
                    "remaining": remaining,
                    "logged_at": logged_at,
                }
                await conn.execute(
                    "INSERT INTO idempotency_results (key, result) VALUES ($1, $2::jsonb) ON CONFLICT (key) DO NOTHING",
                    idempotency_key, _json(result),
                )
                return result

    # ---------- Атомарный RELEASE ----------
    async def release_reservation_atomic(self, consultation_id: str, reason: str,
                                         period_start: datetime | None = None,
                                         period_end: datetime | None = None) -> dict:
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                consultation = await conn.fetchrow(
                    "SELECT * FROM consultations WHERE id=$1 FOR UPDATE", consultation_id
                )
                if consultation is None:
                    return {"released": False}
                if consultation["status"] in ("RESERVED", "ACTIVE"):
                    new_status = ConsultationStatus.EXPIRED if reason == "timeout" else ConsultationStatus.CANCELLED
                    await conn.execute(
                        "UPDATE consultations SET status=$2 WHERE id=$1", consultation_id, new_status
                    )
                    # Текущий период пользователя (паритет с memory-версией); фолбэк —
                    # период по reserved_at, если резерв был в прошлом месяце
                    pid = f"{consultation['user_id']}:{period_start:%Y-%m}" if period_start else None
                    rows = 0
                    if pid:
                        rows = await conn.execute(
                            "UPDATE user_consultation_limits SET reserved_count=GREATEST(reserved_count-1, 0), updated_at=now() WHERE id=$1 AND reserved_count > 0",
                            pid,
                        )
                        if rows.endswith("0"):
                            pid = None
                    if not pid and consultation["reserved_at"]:
                        pid = f"{consultation['user_id']}:{consultation['reserved_at']:%Y-%m}"
                        await conn.execute(
                            """UPDATE user_consultation_limits SET
                               reserved_count=GREATEST(reserved_count-1, 0), updated_at=now()
                               WHERE id=$1 AND reserved_count > 0""",
                            pid,
                        )
                    await conn.execute(
                        """INSERT INTO consultation_transactions
                           (transaction_id, consultation_id, user_id, operation, amount, idempotency_key)
                           VALUES ($1,$2,$3,'RELEASE',0,$4)
                           ON CONFLICT (idempotency_key, operation) DO NOTHING""",
                        f"txn_{await self._new_uuid(conn)}", consultation_id, consultation["user_id"],
                        f"release:{consultation_id}:{reason}",
                    )
                    return {"released": True, "status": new_status}
                return {"released": False, "status": consultation["status"]}

    async def _new_uuid(self, conn) -> str:
        return await conn.fetchval("SELECT gen_random_uuid()::text")

    # ---------- Документы ----------
    async def add_document(self, doc: UploadedDocument) -> UploadedDocument:
        await self._pool.execute(
            """INSERT INTO uploaded_documents
               (id, user_id, session_id, file_name, mime_type, storage_path, status,
                pages_count, created_at, expires_at, language, size_bytes)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)""",
            doc.id, doc.user_id, doc.session_id, doc.file_name, doc.mime_type, doc.storage_path,
            doc.status, doc.pages_count, doc.created_at or utcnow(), doc.expires_at,
            doc.language, doc.size_bytes,
        )
        return doc

    async def get_document(self, doc_id: str) -> UploadedDocument | None:
        row = await self._pool.fetchrow("SELECT * FROM uploaded_documents WHERE id=$1", doc_id)
        if row is None:
            return None
        return UploadedDocument(
            id=row["id"], user_id=row["user_id"], session_id=row["session_id"],
            file_name=row["file_name"], mime_type=row["mime_type"], storage_path=row["storage_path"],
            status=row["status"], pages_count=row["pages_count"], created_at=row["created_at"],
            expires_at=row["expires_at"], language=row["language"], size_bytes=row["size_bytes"],
        )

    async def save_document(self, doc: UploadedDocument) -> None:
        await self._pool.execute(
            """UPDATE uploaded_documents SET status=$2, pages_count=$3, language=$4,
               extracted_text=$5, expires_at=$6 WHERE id=$1""",
            doc.id, doc.status, doc.pages_count, doc.language, doc.extracted_text, doc.expires_at,
        )

    async def session_documents(self, session_id: str) -> list[UploadedDocument]:
        rows = await self._pool.fetch(
            "SELECT * FROM uploaded_documents WHERE session_id=$1 AND status <> 'deleted'",
            session_id,
        )
        return [
            UploadedDocument(
                id=r["id"], user_id=r["user_id"], session_id=r["session_id"], file_name=r["file_name"],
                mime_type=r["mime_type"], storage_path=r["storage_path"], status=r["status"],
                pages_count=r["pages_count"], created_at=r["created_at"], expires_at=r["expires_at"],
                language=r["language"], size_bytes=r["size_bytes"],
            )
            for r in rows
        ]

    async def delete_document(self, doc_id: str) -> None:
        await self._pool.execute("DELETE FROM uploaded_documents WHERE id=$1", doc_id)

    async def add_document_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> None:
        records = [
            (c.doc_chunk_id, c.doc_id, c.user_id, c.session_id, c.text, c.page,
             _to_pg_vector(c.embedding), c.created_at or utcnow())
            for c in chunks
        ]
        await self._pool.executemany(
            """INSERT INTO document_chunks
               (doc_chunk_id, doc_id, user_id, session_id, text, page, embedding, created_at)
               VALUES ($1,$2,$3,$4,$5,$6,$7::vector,$8)
               ON CONFLICT (doc_chunk_id) DO UPDATE SET text=EXCLUDED.text, page=EXCLUDED.page,
               embedding=EXCLUDED.embedding""",
            records,
        )

    async def count_document_chunks(self, doc_id: str) -> int:
        return await self._pool.fetchval(
            "SELECT count(*) FROM document_chunks WHERE doc_id=$1", doc_id
        )

    # ---------- Knowledge ----------
    async def add_knowledge_source(self, source: KnowledgeSource) -> None:
        await self._pool.execute(
            """INSERT INTO knowledge_sources
               (source_id, title, author, published_at, updated_at, version, language, category, url, status, next_review_at)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
               ON CONFLICT (source_id) DO UPDATE SET title=EXCLUDED.title, status=EXCLUDED.status,
               version=EXCLUDED.version, updated_at=EXCLUDED.updated_at""",
            source.source_id, source.title, source.author, _pg_date(source.published_at),
            _pg_date(source.updated_at), source.version, source.language, source.category,
            source.url, source.status, _pg_date(source.next_review_at),
        )

    async def add_knowledge_chunk(self, chunk: KnowledgeChunk) -> None:
        await self._pool.execute(
            """INSERT INTO knowledge_chunks
               (chunk_id, source_id, direction, language, title, text, page, embedding)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8::vector)
               ON CONFLICT (chunk_id) DO NOTHING""",
            chunk.chunk_id, chunk.source_id, chunk.direction, chunk.language, chunk.title,
            chunk.text, chunk.page, _to_pg_vector(chunk.embedding) if chunk.embedding else None,
        )

    async def get_knowledge_source(self, source_id: str) -> KnowledgeSource | None:
        row = await self._pool.fetchrow("SELECT * FROM knowledge_sources WHERE source_id=$1", source_id)
        if row is None:
            return None
        return KnowledgeSource(
            source_id=row["source_id"], title=row["title"], author=row["author"],
            published_at=row["published_at"].isoformat() if row["published_at"] else "",
            updated_at=row["updated_at"].isoformat() if row["updated_at"] else "",
            version=row["version"], language=row["language"], category=row["category"],
            url=row["url"], status=row["status"],
            next_review_at=row["next_review_at"].isoformat() if row["next_review_at"] else "",
        )

    # ---------- Подписки ----------
    async def get_subscription(self, user_id: str) -> Subscription:
        await self._pool.execute(
            "INSERT INTO subscriptions (user_id) VALUES ($1) ON CONFLICT (user_id) DO NOTHING",
            user_id,
        )
        row = await self._pool.fetchrow("SELECT * FROM subscriptions WHERE user_id=$1", user_id)
        return Subscription(
            user_id=row["user_id"], plan=row["plan"], active=row["active"],
            subscription_id=row["subscription_id"] or "", activated_at=row["activated_at"],
            expires_at=row["expires_at"],
        )

    async def save_subscription(self, sub: Subscription) -> None:
        await self._pool.execute(
            """INSERT INTO subscriptions (user_id, plan, active, subscription_id, activated_at, expires_at)
               VALUES ($1,$2,$3,$4,$5,$6)
               ON CONFLICT (user_id) DO UPDATE SET plan=$2, active=$3,
               subscription_id=$4, activated_at=$5, expires_at=$6""",
            sub.user_id, sub.plan, sub.active, sub.subscription_id, sub.activated_at, sub.expires_at,
        )

    # ---------- Webhook idempotency ----------
    async def has_webhook_event(self, event_id: str) -> bool:
        row = await self._pool.fetchrow(
            "SELECT 1 FROM billing_webhook_events WHERE event_id=$1", event_id
        )
        return row is not None

    async def put_webhook_event(self, event_id: str, payload: dict | None = None) -> None:
        await self._pool.execute(
            """INSERT INTO billing_webhook_events (event_id, type, user_id, payload)
               VALUES ($1, $2, $3, $4::jsonb) ON CONFLICT (event_id) DO NOTHING""",
            event_id, (payload or {}).get("type", ""), (payload or {}).get("user_id", ""),
            _json(payload or {}),
        )

    # ---------- Ретеншн (этап B) ----------
    async def delete_expired_documents(self, now: datetime | None = None) -> list[UploadedDocument]:
        now = now or utcnow()
        rows = await self._pool.fetch(
            """DELETE FROM uploaded_documents WHERE expires_at IS NOT NULL AND expires_at < $1
               RETURNING id, user_id, session_id, file_name, mime_type, storage_path, status,
               pages_count, created_at, expires_at, language, size_bytes""",
            now,
        )
        return [
            UploadedDocument(
                id=r["id"], user_id=r["user_id"], session_id=r["session_id"], file_name=r["file_name"],
                mime_type=r["mime_type"], storage_path=r["storage_path"], status=r["status"],
                pages_count=r["pages_count"], created_at=r["created_at"], expires_at=r["expires_at"],
                language=r["language"], size_bytes=r["size_bytes"],
            )
            for r in rows
        ]

    async def delete_audit_before(self, cutoff: datetime) -> int:
        status = await self._pool.execute("DELETE FROM audit_events WHERE timestamp < $1", cutoff)
        try:
            return int(status.split()[-1])
        except ValueError:
            return 0

    # ---------- Rag retrieval logs (ТЗ §8) ----------
    async def append_rag_retrieval_log(self, entry: dict) -> None:
        await self._pool.execute(
            """INSERT INTO rag_retrieval_logs
               (session_id, query_hash, rag_mode, source_ids, chunk_ids, top_score, created_at)
               VALUES ($1,$2,$3,$4::jsonb,$5::jsonb,$6,$7)""",
            entry.get("session_id", ""), entry.get("query_hash", ""), entry.get("rag_mode", "knowledge"),
            _json(entry.get("source_ids", [])), _json(entry.get("chunk_ids", [])),
            entry.get("top_score", 0.0), _ts_or_now(entry.get("created_at")),
        )


def _to_pg_vector(embedding) -> str | None:
    if embedding is None:
        return None
    return "[" + ",".join(f"{x:.6g}" for x in embedding) + "]"


def _period_end(period_start: datetime) -> datetime:
    year = period_start.year + 1 if period_start.month == 12 else period_start.year
    month = 1 if period_start.month == 12 else period_start.month + 1
    return datetime(year, month, 1, tzinfo=timezone.utc)


# ---------- Fail-closed: нормализация ошибок БД (этап B/C) ----------
# Любой сбой соединения/запроса → MCPError DB_UNAVAILABLE (503) + метрика.
# Никакого тихого отката на память: деградация всегда видимая (ADR-001).

_DB_EXC_TYPES: tuple = (ConnectionError, OSError, TimeoutError, RuntimeError)


def _dbop(method):
    import functools

    from .metrics import METRICS

    @functools.wraps(method)
    async def wrapper(self, *args, **kwargs):
        try:
            return await method(self, *args, **kwargs)
        except MCPError:
            raise
        except asyncpg.PostgresError as exc:
            METRICS.counter("cardio_db_unavailable_total", "DB_UNAVAILABLE errors by tool").inc(where="pg_storage", err=type(exc).__name__)
            METRICS.counter("cardio_fail_closed_total", "Fail-closed refusals (no unverified medical answer served)").inc(reason="db_unavailable")
            raise MCPError(ErrorCode.DB_UNAVAILABLE, f"База данных недоступна: {type(exc).__name__}", 503) from exc
        except _DB_EXC_TYPES as exc:
            METRICS.counter("cardio_db_unavailable_total", "DB_UNAVAILABLE errors by tool").inc(where="pg_storage", err=type(exc).__name__)
            METRICS.counter("cardio_fail_closed_total", "Fail-closed refusals (no unverified medical answer served)").inc(reason="db_unavailable")
            raise MCPError(ErrorCode.DB_UNAVAILABLE, f"База данных недоступна: {type(exc).__name__}", 503) from exc

    return wrapper


def _normalize_db_errors() -> None:
    import inspect

    for name, fn in list(vars(PgStorage).items()):
        if name.startswith("_") or not inspect.iscoroutinefunction(fn):
            continue
        setattr(PgStorage, name, _dbop(fn))


_normalize_db_errors()
