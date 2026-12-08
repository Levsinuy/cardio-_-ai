"""Locust-сценарий этапа D: 500 concurrent на POST /api/v1/chat/message.

Реалистичное распределение нагрузки (ТЗ §3 сценарии):
- 55% вопрос по утверждённой базе (knowledge, on-topic);
- 10% off-topic → found=false (честный отказ);
- 15% режим документа (Document RAG);
- 5% critical-сигнал (экстренный шаблон, без списания);
- 5% warning-сигнал (требуется очная оценка);
- 10% завершение консультации + новая сессия (полный цикл списания).

Критерии: p95 ≤ 4.5 s, 5xx ≤ 1%, без утечек пула соединений.
Запуск:
  locust -f loadtests/locustfile.py --headless -u 500 -r 50 --run-time 3m \
         --host http://127.0.0.1:8800 --csv loadtests/results/load
"""

from __future__ import annotations

import random
import uuid

from locust import HttpUser, between, task

DIRECTIONS = ["ihd", "blood_pressure", "arrhythmia", "heart_failure", "other"]

ON_TOPIC_QUESTIONS = [
    "Что такое артериальная гипертензия и как измерять давление?",
    "Что такое ишемическая болезнь сердца и стенокардия?",
    "Что такое аритмия и перебои в работе сердца?",
    "Что такое сердечная недостаточность, одышка и отёки?",
    "Как вести дневник давления и что там записывать?",
    "Какие факторы риска ишемической болезни сердца?",
    "Какая максимальная ЧСС считается высокой при нагрузке?",
]
OFF_TOPIC_QUESTIONS = [
    "Как приготовить борщ?",
    "Какая погода будет на выходных?",
    "Расскажи анекдот",
    "Что посмотреть в отпуске?",
]
DOCUMENT_QUESTIONS = [
    "Сколько экстрасистол зафиксировано и какая максимальная ЧСС?",
    "Что в заключении по результатам мониторирования?",
]
CRITICAL_QUESTIONS = [
    "Внезапная сильная боль в груди и не хватает воздуха",
    "Потерял сознание на секунды, острое резкое ухудшение состояния",
]
WARNING_QUESTIONS = [
    "У меня давление 190/110, что это значит?",
    "Давление 180/120 и сильное головокружение",
]
HOLTER_TXT = (
    "Результат суточного мониторирования ЭКГ (Холтер).\n"
    "Средняя ЧСС за сутки: 74 уд/мин. Максимальная ЧСС: 142 уд/мин при нагрузке.\n"
    "Зарегистрировано 213 одиночных желудочковых экстрасистол, парных не выявлено.\n"
    "Эпизодов депрессии сегмента ST не обнаружено. Нарушений проводимости не выявлено.\n"
    "Заключение: циркадный ритм сохранён, патологических пауз не зафиксировано."
)


class CardioUser(HttpUser):
    wait_time = between(0.5, 2.0)
    weight = 1

    def on_start(self) -> None:
        self.user_id = f"load-user-{uuid.uuid4().hex[:12]}"
        self.direction = random.choice(DIRECTIONS)
        self.doc_id = None
        self.consultation_id = None
        r = self.client.post("/api/v1/sessions", json={"direction": self.direction},
                             headers={"X-User-Id": self.user_id})
        if r.status_code == 200:
            self.session_id = r.json()["session_id"]
        else:
            self.session_id = None
        # 15% пользователей загружают документ (максимум раз)
        if random.random() < 0.15:
            self._upload_document()

    def _upload_document(self) -> None:
        r = self.client.post(
            "/api/v1/documents/upload",
            files={"file": ("holter.txt", HOLTER_TXT.encode(), "text/plain")},
            data={"session_id": self.session_id or ""},
            headers={"X-User-Id": self.user_id},
            name="/api/v1/documents/upload",
        )
        if r.status_code == 200:
            self.doc_id = r.json().get("doc_id")

    def _new_session(self) -> None:
        r = self.client.post("/api/v1/sessions", json={"direction": random.choice(DIRECTIONS)},
                             headers={"X-User-Id": self.user_id})
        if r.status_code == 200:
            self.session_id = r.json()["session_id"]
            self.doc_id = None
            self.consultation_id = None

    def _chat(self, message: str, name: str, doc_id: str | None = None):
        body = {"session_id": self.session_id, "message": message}
        if doc_id:
            body["doc_id"] = doc_id
        r = self.client.post("/api/v1/chat/message", json=body,
                             headers={"X-User-Id": self.user_id}, name=name)
        if r.status_code == 200:
            cid = r.json().get("consultation_id")
            if cid:
                self.consultation_id = cid
        return r

    @task(55)
    def knowledge_on_topic(self) -> None:
        if not self.session_id:
            return
        self._chat(random.choice(ON_TOPIC_QUESTIONS), "/api/v1/chat/message [knowledge]")

    @task(10)
    def knowledge_off_topic(self) -> None:
        if not self.session_id:
            return
        self._chat(random.choice(OFF_TOPIC_QUESTIONS), "/api/v1/chat/message [off-topic]")

    @task(15)
    def document_mode(self) -> None:
        if not self.session_id or not self.doc_id:
            return
        self._chat(random.choice(DOCUMENT_QUESTIONS), "/api/v1/chat/message [document]", doc_id=self.doc_id)

    @task(5)
    def critical_symptom(self) -> None:
        if not self.session_id:
            return
        self._chat(random.choice(CRITICAL_QUESTIONS), "/api/v1/chat/message [critical]")

    @task(5)
    def warning_symptom(self) -> None:
        if not self.session_id:
            return
        self._chat(random.choice(WARNING_QUESTIONS), "/api/v1/chat/message [warning]")

    @task(10)
    def complete_consultation(self) -> None:
        """Полный цикл: завершение активной консультации (списание/релиз) + новая сессия."""
        if not self.consultation_id:
            return
        r = self.client.post(f"/api/v1/consultations/{self.consultation_id}/complete",
                             headers={"X-User-Id": self.user_id},
                             name="/api/v1/consultations/{id}/complete")
        if r.status_code == 200:
            self._new_session()
