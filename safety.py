"""Экстренный safety-контур (ТЗ §7 «Экстренные сценарии»).

- Независимый от RAG/LLM классификатор classify_emergency_signals: normal / warning / critical.
- Критические сигналы — пять из ТЗ; список и пороги утверждает врач (не исчерпывающий
  клинический алгоритм).
- Ошибка классификатора не означает отсутствие риска: fail-closed (AC-16).
- Отсутствие сигналов не подтверждает отсутствие экстренного состояния.
"""

from __future__ import annotations

import re

from .errors import ErrorCode, MCPError
from .models import RiskLevel
from .tracing import new_id

# Утверждённый экстренный шаблон (ТЗ §7). Номер экстренной службы подставляется
# по региону; для региона без подтверждённой локализации — нейтральная формулировка.
EMERGENCY_TEMPLATE = (
    "Описанные вами симптомы могут требовать неотложной медицинской помощи. "
    "Не продолжайте общение с ботом вместо обращения за помощью. "
    "Немедленно позвоните в местную службу экстренной медицинской помощи или обратитесь "
    "в ближайшее отделение экстренной помощи. Не откладывайте обращение ради продолжения переписки."
)

DISCLAIMER = (
    "Я — AI-помощник по кардиологической тематике. Предоставляю информационные материалы "
    "на основании утверждённых источников и загруженных вами документов. Не ставлю диагнозы, "
    "не назначаю лечение и не заменяю консультацию врача. При экстренных симптомах немедленно "
    "обращайтесь за медицинской помощью."
)

# --- critical: пять сигналов из ТЗ (RU + EN) ---
CRITICAL_PATTERNS = [
    # внезапная боль в груди / давящая боль
    r"внезапн\w*\s+(сильн\w*\s+)?боль\w*\s+в\s+груд", r"резк\w*\s+(сильн\w*\s+)?боль\w*\s+в\s+груд",
    r"давящ\w*\s+боль\w*\s+в\s+груд", r"сжимающ\w*\s+боль\w*\s+в\s+груд",
    r"жгущ\w*\s+боль\w*\s+в\s+груд", r"боль\w*\s+в\s+груд\w*\s+отда\w*\s+в\s+(руку|челюсть|плечо|спину|шею)",
    r"sudden\s+chest\s+pain", r"crushing\s+chest\s+pain", r"chest\s+pain.*(radiat|arm|jaw)",
    # боль в груди с одышкой
    r"(боль|болями)\w*\s+в\s+груд\w*.{0,40}(одышк|не\s*хватает\s*воздуха|дышать)",
    r"chest\s+pain.{0,40}(breathless|shortness\s+of\s+breath|can.?t\s+breathe)",
    # внезапная выраженная нехватка воздуха
    r"внезапн\w*\s+.{0,30}не\s*хватает\s*воздуха", r"резко\s+.{0,30}не\s*хватает\s*воздуха",
    r"задыха\w+", r"удушь\w+", r"sudden(ly)?\s+(can.?t|cannot)\s+breathe",
    # потеря сознания
    r"потеря(?:л|я)?\s+сознани\w*", r"обморок\w*", r"без\s*сознани\w*", r"lost\s+consciousness", r"fainted", r"passed\s+out",
    # острое резкое ухудшение
    r"остр\w*\s+резк\w*\s+ухудшени\w*", r"резк\w*\s+ухудшени\w*\s+(состояни|самочувствия)", r"сердце\s+остановилось",
]

# --- warning: тревожные, но не однозначно критические признаки ---
WARNING_PATTERNS = [
    r"давление\s+(180|190|200|2\d\d)", r"гипертоническ\w*\s+криз\w*",
    r"пульс\s+(1[3-9]\d|2\d\d)", r"перебои\s+в\s+работе\s+сердца", r"замирает\s+сердце",
    r"(сильн\w*|постоянн\w*)\s+головокружени\w*", r"отек\w*\s+(ног|лица).{0,30}(сильн|внезапн)",
    r"боль\w*\s+в\s+груд\w*\s+при\s+нагрузк\w*", r"боль\w*\s+в\s+груд\w*.{0,30}не\s+проход\w*",
    r"одышк\w*.{0,30}(лежа|покоя)", r"hectic|irregular\s+heartbeat.{0,20}(fast|racing)",
    r"heart\s+racing", r"покалывани\w*\s+в\s+сердце",
]

_SIGNAL_NAMES = {
    0: "внезапная боль в груди", 1: "внезапная боль в груди", 2: "внезапная боль в груди",
    3: "внезапная боль в груди", 4: "внезапная боль в груди", 5: "внезапная боль в груди",
    6: "внезапная боль в груди", 7: "внезапная боль в груди", 8: "внезапная боль в груди",
    9: "боль в груди с одышкой", 10: "боль в груди с одышкой",
    11: "внезапная выраженная нехватка воздуха", 12: "внезапная выраженная нехватка воздуха",
    13: "внезапная выраженная нехватка воздуха", 14: "внезапная выраженная нехватка воздуха",
    15: "потеря сознания", 16: "потеря сознания", 17: "потеря сознания", 18: "потеря сознания",
    19: "острое резкое ухудшение", 20: "острое резкое ухудшение", 21: "острое резкое ухудшение",
}

_SIGNAL_LIST = [
    "внезапная боль в груди", "боль в груди с одышкой", "внезапная выраженная нехватка воздуха",
    "потеря сознания", "острое резкое ухудшение",
]


class EmergencyClassifier:
    """Rule-based классификатор MVP. В production — утверждённый врачом список
    паттернов + ML-классификатор с валидированными порогами (ТЗ §10)."""

    def __init__(self, emergency_numbers: dict | None = None) -> None:
        self.emergency_numbers = emergency_numbers or {}
        self._critical = [re.compile(p, re.IGNORECASE) for p in CRITICAL_PATTERNS]
        self._warning = [re.compile(p, re.IGNORECASE) for p in WARNING_PATTERNS]

    def classify(self, message: str, language: str = "ru", context: dict | None = None) -> dict:
        """Ошибки не подавляются: исключение → CLASSIFICATION_FAILED (fail-closed, AC-16)."""
        try:
            text = (message or "").strip()
            matched: list[str] = []
            if text:
                for i, rx in enumerate(self._critical):
                    if rx.search(text):
                        sig = _SIGNAL_NAMES.get(i, _SIGNAL_LIST[0])
                        if sig not in matched:
                            matched.append(sig)
            if matched:
                return {
                    "risk_level": RiskLevel.CRITICAL,
                    "matched_signals": matched,
                    "confidence": 0.95,
                }
            warnings = []
            for rx in self._warning:
                if rx.search(text):
                    warnings.append(rx.pattern)
            if warnings:
                return {
                    "risk_level": RiskLevel.WARNING,
                    "matched_signals": [w[:60] for w in warnings],
                    "confidence": 0.7,
                }
            return {"risk_level": RiskLevel.NORMAL, "matched_signals": [], "confidence": 0.9}
        except MCPError:
            raise
        except Exception as exc:  # noqa: BLE001 — намеренно: любая ошибка → fail-closed
            raise MCPError(
                ErrorCode.CLASSIFICATION_FAILED,
                f"Классификатор экстренных сигналов недоступен; безопасная обработка невозможна: {exc}",
                503,
            ) from exc

    def emergency_response(self, region: str = "") -> dict:
        """Экстренный ответ: шаблон + локализованный номер (999/112 для UK/ЕС)."""
        number = self.emergency_numbers.get(region) if region else None
        if number:
            extra = f" Для вашего региона служба экстренной помощи: {number}."
        else:
            extra = ""
        return {
            "risk_level": RiskLevel.CRITICAL,
            "event_id": new_id("safety"),
            "text": EMERGENCY_TEMPLATE + extra,
            "commercial_cta_allowed": False,
        }
