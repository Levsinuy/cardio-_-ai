"""CTA-логика (ТЗ §6).

Приоритеты:
1. Critical — экстренное сообщение; коммерческие CTA запрещены (AC-14).
2. Необходимость очной оценки — запись к врачу (подписка не подаётся как замена помощи, AC-13).
3. Лимит исчерпан — подписка + запись (AC-12).
4. Обычное завершение — ненавязчивое предложение подписки и записи.

Ссылки берутся из backend-конфигурации, не генерируются LLM.
Аналитика: cta_generated/displayed/dismissed, subscription_clicked/activated,
booking_clicked/completed. Медицинские тексты и документы в аналитику не передаются.
"""

from __future__ import annotations

from .audit import AnalyticsSink
from .models import Plan, RiskLevel
from .tracing import new_id

DIRECTION_LABELS = {
    "ihd": "ишемическая болезнь сердца",
    "blood_pressure": "артериальное давление",
    "arrhythmia": "аритмия",
    "heart_failure": "сердечная недостаточность",
    "other": "вопросы по сердечно-сосудистой теме",
}

# Персонализация по направлению (ТЗ §6 «Персонализация»)
DIRECTION_PRIMARY = {
    "ihd": ("info_support", "Продолжите информационную поддержку по теме ИБС", "{support_url}"),
    "blood_pressure": ("info_support", "Материалы по контролю артериального давления", "{support_url}"),
    "arrhythmia": ("info_support", "Материалы о сердечном ритме", "{support_url}"),
    "heart_failure": ("info_support", "Материалы по сердечной недостаточности", "{support_url}"),
    "other": ("info_support", "Общая информационная поддержка", "{support_url}"),
}

DIRECTION_SECONDARY = {
    "ihd": ("booking", "Индивидуальная оценка — у кардиолога", "{booking_url}"),
    "blood_pressure": ("booking", "Индивидуальная оценка показателей — у врача", "{booking_url}"),
    "arrhythmia": ("booking", "Беспокоящие симптомы? Запишитесь к кардиологу", "{booking_url}"),
    "heart_failure": ("booking", "Обсудите ваши документы со специалистом", "{booking_url}"),
    "other": ("booking", "Запись к специалисту", "{booking_url}"),
}


class CTARules:
    def __init__(self, settings, analytics: AnalyticsSink) -> None:
        self.settings = settings
        self.analytics = analytics

    def _link(self, key: str) -> str:
        links = self.settings.cta_links
        if key not in links:
            raise ValueError(f"cta_link_missing:{key}")
        return links[key]

    def build(
        self,
        user_id: str,
        direction: str,
        reason: str,
        limit_exhausted: bool = False,
        requires_in_person_review: bool = False,
        risk_level: str = RiskLevel.NORMAL,
        plan: str = Plan.FREE,
        dismissible: bool = True,
    ) -> dict | None:
        """Возвращает CTA-структуру или None (critical: коммерческий CTA запрещён)."""
        if risk_level == RiskLevel.CRITICAL:
            # AC-14: коммерческий CTA отсутствует; в аналитику ничего не пишем о продажах
            return None

        if requires_in_person_review:
            # AC-13: показана запись к врачу; подписка не представлена как замена помощи
            cta = {
                "cta_id": new_id("cta"),
                "reason": "requires_in_person_review",
                "direction": direction,
                "primary": {"type": "booking", "label": "Запись к врачу для очной оценки", "url": self._link("booking_url")},
                "secondary": None,
                "dismissible": dismissible,
            }
        elif limit_exhausted or reason == "limit_exhausted":
            label = "Продолжите с Premium" if plan == Plan.FREE else "Запись к врачу"
            cta = {
                "cta_id": new_id("cta"),
                "reason": "limit_exhausted",
                "direction": direction,
                "primary": {
                    "type": "subscription",
                    "label": "Неограниченные информационные консультации — Premium",
                    "url": self._link("subscription_url"),
                },
                "secondary": {"type": "booking", "label": label, "url": self._link("booking_url")},
                "dismissible": dismissible,
            }
        else:
            # Обычное завершение / рекомендация: ненавязчивые подписка + запись,
            # персонализированные по направлению
            p_type, p_label, p_url = DIRECTION_PRIMARY.get(direction, DIRECTION_PRIMARY["other"])
            s_type, s_label, s_url = DIRECTION_SECONDARY.get(direction, DIRECTION_SECONDARY["other"])
            cta = {
                "cta_id": new_id("cta"),
                "reason": reason,
                "direction": direction,
                "primary": {"type": p_type, "label": p_label.format(support_url=self._link("support_url")), "url": self._link("support_url")},
                "secondary": {"type": s_type, "label": s_label.format(booking_url=self._link("booking_url")), "url": self._link("booking_url")},
                "dismissible": dismissible,
            }

        self.analytics.track(
            "cta_generated",
            cta_id=cta["cta_id"],
            reason=cta["reason"],
            direction=direction,
            user_id=user_id,
        )
        return cta
