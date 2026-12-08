"""Лимиты и биллинг (ТЗ §5).

Ключевые свойства:
- Атомарное резервирование reserve_consultation: без него возможен перерасход
  при параллельных запросах (ТЗ §10 «Открытые вопросы», AC-03).
- Идемпотентность повторов log_consultation / reserve_consultation (AC-04).
- Календарный месяц в бизнес-таймзоне (по умолчанию Europe/Moscow), timestamps в UTC.
- Состояния: CREATED → LIMIT_CHECK → RESERVED → ACTIVE → COMPLETED → CHARGED;
  дополнительные: REJECTED, CANCELLED, EXPIRED. Тайм-аут неактивности 30 минут.

Этап B (ADR-002): методы стали асинхронными. Атомарность определяется бэкендом
хранения:
- postgres (PgStorage.supports_atomic_limits): весь резерв/списание/релиз —
  одна SQL-транзакция с SELECT ... FOR UPDATE строки лимита
  (user_consultation_limits) и INSERT транзакции; идемпотентность — UNIQUE
  (idempotency_key, operation) + кэш результата в idempotency-таблице.
- memory (MVP/тесты): та же семантика через per-user threading.RLock в одном
  процессе (AC-03).

Контракты и коды ошибок не изменились.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from .errors import ErrorCode, MCPError
from .models import Consultation, ConsultationStatus, Plan, Transaction
from .repositories import utcnow
from .tracing import new_id


class LimitService:
    def __init__(self, storage, settings) -> None:
        self.storage = storage
        self.settings = settings
        self._locks: dict[str, threading.RLock] = {}
        self._locks_guard = threading.RLock()

    @property
    def _atomic(self) -> bool:
        return bool(getattr(self.storage, "supports_atomic_limits", False))

    def _user_lock(self, user_id: str):
        import threading

        with self._locks_guard:
            if user_id not in self._locks:
                self._locks[user_id] = threading.RLock()
            return self._locks[user_id]

    # ---------- Периоды ----------
    def current_period(self, now: datetime | None = None) -> tuple[datetime, datetime]:
        """Календарный месяц в бизнес-таймзоне; границы возвращаются как aware UTC."""
        tz = ZoneInfo(self.settings.business_timezone)
        local = (now or utcnow()).astimezone(tz)
        start_local = local.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        next_year, next_month = (start_local.year + 1, 1) if start_local.month == 12 else (start_local.year, start_local.month + 1)
        end_local = start_local.replace(year=next_year, month=next_month)
        return start_local.astimezone(timezone.utc), end_local.astimezone(timezone.utc)

    def plan_limit(self, plan: str) -> int | None:
        """None = без количественного ограничения (premium, fair use)."""
        if plan == Plan.PREMIUM:
            return None
        return self.settings.free_consultations_per_month

    async def _period_for(self, user_id: str, plan: str):
        start, end = self.current_period()
        limit_total = self.plan_limit(plan)
        return await self.storage.get_or_create_period(
            user_id, start, end, limit_total if limit_total is not None else 10**9, plan
        )

    # ---------- check_consultation_limit ----------
    async def check_consultation_limit(self, user_id: str, request_id: str = "") -> dict:
        user = await self.storage.get_user(user_id)
        period = await self._period_for(user_id, user.plan)
        limit = self.plan_limit(user.plan)
        remaining = None if limit is None else max(0, limit - period.used_count - period.reserved_count)
        allowed = True if remaining is None else remaining > 0
        return {
            "plan": user.plan,
            "limit": limit,
            "used": period.used_count,
            "remaining": remaining,
            "period_start": period.period_start.isoformat(),
            "period_end": period.period_end.isoformat(),
            "allowed": allowed,
        }

    # ---------- reserve_consultation (атомарно) ----------
    async def reserve_consultation(self, user_id: str, session_id: str, idempotency_key: str) -> dict:
        cached = await self.storage.get_idempotent(idempotency_key) if idempotency_key else None
        if cached:
            return cached

        if self._atomic:
            # PostgreSQL: резерв целиком в одной транзакции (FOR UPDATE строки лимита)
            user = await self.storage.get_user(user_id)
            limit_total = self.plan_limit(user.plan)
            start, end = self.current_period()
            return await self.storage.reserve_consultation_atomic(
                user_id=user_id, session_id=session_id, idempotency_key=idempotency_key,
                period_start=start, period_end=end,
                limit_total=limit_total if limit_total is not None else 10**9,
                unlimited=limit_total is None, plan_type=user.plan,
            )

        with self._user_lock(user_id):
            cached = await self.storage.get_idempotent(idempotency_key) if idempotency_key else None
            if cached:
                return cached

            user = await self.storage.get_user(user_id)
            session = await self.storage.get_session(session_id)

            # Уже есть активная консультация этой сессии — второй резерв не нужен
            existing = await self.storage.find_active_consultation(user_id, session_id)
            if existing is not None:
                raise MCPError(
                    ErrorCode.ALREADY_RESERVED,
                    f"В сессии уже есть активная консультация {existing.id}; присоединяйтесь к ней",
                    409,
                )

            period = await self._period_for(user_id, user.plan)
            limit = self.plan_limit(user.plan)
            remaining = None if limit is None else max(0, limit - period.used_count - period.reserved_count)
            if remaining is not None and remaining <= 0:
                raise MCPError(
                    ErrorCode.LIMIT_EXCEEDED,
                    "Лимит консультаций на календарный месяц исчерпан",
                    402,
                )

            consultation = Consultation(
                id=new_id("cons"),
                user_id=user_id,
                session_id=session_id,
                direction=session.direction,
                status=ConsultationStatus.RESERVED,
                idempotency_key=idempotency_key or new_id("idem"),
                reserved_at=utcnow(),
            )
            await self.storage.add_consultation(consultation)

            if remaining is not None:
                period.reserved_count += 1
                await self.storage.save_period(period)

            txn = Transaction(
                transaction_id=new_id("txn"),
                consultation_id=consultation.id,
                user_id=user_id,
                operation="RESERVE",
                amount=0,
                idempotency_key=consultation.idempotency_key,
                created_at=utcnow(),
            )
            await self.storage.add_transaction(txn)

            session.consultation_id = consultation.id
            await self.storage.save_session(session)

            result = {
                "reservation_id": consultation.id,
                "status": consultation.status,
                "remaining": remaining,
            }
            if idempotency_key:
                await self.storage.put_idempotent(idempotency_key, result)
            return result

    # ---------- log_consultation (финальное списание, идемпотентно) ----------
    async def log_consultation(
        self,
        user_id: str,
        direction: str,
        session_id: str,
        consultation_id: str,
        idempotency_key: str,
    ) -> dict:
        cached = await self.storage.get_idempotent(idempotency_key)
        if cached:
            return cached

        if self._atomic:
            # PostgreSQL: списание целиком в одной транзакции (FOR UPDATE строки лимита)
            user = await self.storage.get_user(user_id)
            limit_total = self.plan_limit(user.plan)
            start, end = self.current_period()
            return await self.storage.log_consultation_atomic(
                user_id=user_id, consultation_id=consultation_id,
                idempotency_key=idempotency_key, session_id=session_id, direction=direction,
                period_start=start, period_end=end,
                limit_total=limit_total if limit_total is not None else 10**9,
                unlimited=limit_total is None, plan_type=user.plan,
            )

        with self._user_lock(user_id):
            cached = await self.storage.get_idempotent(idempotency_key)
            if cached:
                return cached

            consultation = await self.storage.get_consultation(consultation_id)
            if consultation is None or consultation.user_id != user_id:
                raise MCPError(ErrorCode.INVALID_REQUEST, "Консультация не найдена", 404)

            if consultation.status == ConsultationStatus.CHARGED or consultation.charged_at:
                raise MCPError(
                    ErrorCode.CONSULTATION_ALREADY_LOGGED,
                    "Консультация уже учтена; повторное списание запрещено (AC-04)",
                    409,
                )
            if consultation.status not in (ConsultationStatus.RESERVED, ConsultationStatus.ACTIVE, ConsultationStatus.COMPLETED):
                raise MCPError(ErrorCode.LIMIT_EXCEEDED, f"Списание невозможно: статус {consultation.status}", 409)

            user = await self.storage.get_user(user_id)
            period = await self._period_for(user_id, user.plan)
            if period.plan_type != user.plan:
                period.plan_type = user.plan
            period.used_count += 1
            if period.reserved_count > 0:
                period.reserved_count -= 1
            await self.storage.save_period(period)

            consultation.status = ConsultationStatus.CHARGED
            consultation.charged_at = utcnow()
            await self.storage.save_consultation(consultation)

            session = await self.storage.get_session(session_id)
            session.charged = True
            session.consultation_id = None
            session.status = "completed"
            session.completed_at = utcnow()
            await self.storage.save_session(session)

            txn = Transaction(
                transaction_id=new_id("txn"),
                consultation_id=consultation_id,
                user_id=user_id,
                operation="CHARGE",
                amount=1,
                idempotency_key=idempotency_key,
                created_at=utcnow(),
            )
            await self.storage.add_transaction(txn)

            result = {
                "consultation_id": consultation_id,
                "status": consultation.status,
                "charged": True,
                "remaining": (await self.check_consultation_limit(user_id))["remaining"],
                "logged_at": txn.created_at.isoformat(),
            }
            await self.storage.put_idempotent(idempotency_key, result)
            return result

    # ---------- RELEASE (отмена резерва без списания) ----------
    async def release_reservation(self, consultation_id: str, reason: str) -> dict:
        if self._atomic:
            start, end = self.current_period()
            return await self.storage.release_reservation_atomic(
                consultation_id, reason, period_start=start, period_end=end
            )

        consultation = await self.storage.get_consultation(consultation_id)
        if consultation is None:
            return {"released": False}
        if consultation.status in (ConsultationStatus.RESERVED, ConsultationStatus.ACTIVE):
            consultation.status = ConsultationStatus.EXPIRED if reason == "timeout" else ConsultationStatus.CANCELLED
            await self.storage.save_consultation(consultation)
            user = await self.storage.get_user(consultation.user_id)
            period = await self._period_for(consultation.user_id, user.plan)
            if period.reserved_count > 0:
                period.reserved_count -= 1
                await self.storage.save_period(period)
            await self.storage.add_transaction(Transaction(
                transaction_id=new_id("txn"),
                consultation_id=consultation_id,
                user_id=consultation.user_id,
                operation="RELEASE",
                amount=0,
                idempotency_key=f"release:{consultation_id}:{reason}",
                created_at=utcnow(),
            ))
            return {"released": True, "status": consultation.status}
        return {"released": False, "status": consultation.status}

    # ---------- Тайм-аут неактивности ----------
    async def expire_if_inactive(self, session_id: str, now: datetime | None = None) -> bool:
        """Возвращение после тайм-аута создаёт новую консультацию: активный
        резерв сессии переводится в EXPIRED и освобождается (ТЗ §5)."""
        session = await self.storage.get_session(session_id)
        if session.consultation_id is None:
            return False
        now = now or utcnow()
        last = session.last_activity_at or session.started_at
        if last and (now - last) > timedelta(minutes=self.settings.inactivity_timeout_minutes):
            await self.release_reservation(session.consultation_id, "timeout")
            session.consultation_id = None
            session.status = "expired"
            await self.storage.save_session(session)
            return True
        return False

    # ---------- Подписка ----------
    async def apply_subscription_activated(self, user_id: str, plan: str, expires_at: datetime | None) -> dict:
        """subscription_activated: обновить тариф; повторный webhook не активирует
        подписку повторно (уникальность event_id проверяется на уровне webhook)."""
        user = await self.storage.get_user(user_id)
        user.plan = plan
        await self.storage.save_user(user)
        sub = await self.storage.get_subscription(user_id)
        sub.plan = plan
        sub.active = True
        sub.activated_at = utcnow()
        sub.expires_at = expires_at
        await self.storage.save_subscription(sub)
        return {"plan": plan, "active": True, "expires_at": expires_at.isoformat() if expires_at else None}

    async def apply_subscription_expired(self, user_id: str) -> dict:
        """subscription_expired: вернуть Free, сохранив уже использованные
        консультации текущего месяца (лимит не восстанавливается)."""
        user = await self.storage.get_user(user_id)
        user.plan = Plan.FREE
        await self.storage.save_user(user)
        sub = await self.storage.get_subscription(user_id)
        sub.active = False
        sub.plan = Plan.FREE
        await self.storage.save_subscription(sub)
        period = await self._period_for(user_id, Plan.FREE)
        return {
            "plan": Plan.FREE,
            "used_this_month": period.used_count,
            "remaining": (await self.check_consultation_limit(user_id))["remaining"],
        }
