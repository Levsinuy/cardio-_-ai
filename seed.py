"""ДЕМОНСТРАЦИОННЫЙ корпус Knowledge RAG — только для проверки пайплайна и тестов AC.

ВАЖНО (ТЗ §4, §10): реальные источники (клинические рекомендации ESC, национальные
рекомендации, протоколы клиники, материалы медицинского редактора) загружает
утверждённый медицинский эксперт. Тексты ниже — учебные заглушки для калибровки
поиска (threshold), а не медицинские утверждения для продакшена.
URL источников — внутренние демонстрационные идентификаторы, не внешние ссылки.
"""

from __future__ import annotations

from core.models import KnowledgeChunk, KnowledgeSource


def seed_knowledge_base(storage, embedder) -> None:
    sources = SEED_SOURCES
    for s in sources:
        storage.add_knowledge_source(s)

    for i, (source_id, direction, language, text, page) in enumerate(SEED_CHUNKS):
        chunk = KnowledgeChunk(
            chunk_id=f"KC-{i:04d}",
            source_id=source_id,
            direction=direction,
            language=language,
            title=storage.knowledge_sources[source_id].title,
            text=text,
            page=page,
        )
        chunk.embedding = embedder.embed(text)
        storage.add_knowledge_chunk(chunk)


SEED_SOURCES = [
    KnowledgeSource(
        source_id="SRC-HT-001",
        title="Демонстрационный справочник: артериальная гипертензия",
        author="Демо-медредактор",
        published_at="2025-01-15", updated_at="2025-11-01", version="1.2",
        language="ru", category="справочник",
        url="internal://demo-corpus/htn", status="approved", next_review_at="2026-05-01",
    ),
    KnowledgeSource(
        source_id="SRC-IHD-001",
        title="Демонстрационные материалы: ишемическая болезнь сердца",
        author="Демо-медредактор",
        published_at="2025-02-10", updated_at="2025-10-20", version="1.1",
        language="ru", category="материалы",
        url="internal://demo-corpus/ihd", status="approved", next_review_at="2026-04-01",
    ),
    KnowledgeSource(
        source_id="SRC-ARR-001",
        title="Демонстрационные материалы: нарушения ритма сердца",
        author="Демо-медредактор",
        published_at="2025-03-05", updated_at="2025-09-15", version="1.0",
        language="ru", category="материалы",
        url="internal://demo-corpus/arr", status="approved", next_review_at="2026-03-01",
    ),
    KnowledgeSource(
        source_id="SRC-HF-001",
        title="Демонстрационные материалы: сердечная недостаточность",
        author="Демо-медредактор",
        published_at="2025-04-01", updated_at="2025-08-30", version="1.0",
        language="ru", category="материалы",
        url="internal://demo-corpus/hf", status="approved", next_review_at="2026-02-01",
    ),
    KnowledgeSource(
        source_id="SRC-GEN-001-EN",
        title="Demo reference: blood pressure basics (English)",
        author="Demo medical editor",
        published_at="2025-05-01", updated_at="2025-07-01", version="1.0",
        language="en", category="reference",
        url="internal://demo-corpus/bp-en", status="approved", next_review_at="2026-01-01",
    ),
    KnowledgeSource(
        source_id="SRC-OLD-001",
        title="Устаревшая версия справочника (deprecated)",
        author="Демо-медредактор",
        published_at="2020-01-01", updated_at="2022-01-01", version="0.9",
        language="ru", category="справочник",
        url="internal://demo-corpus/old", status="deprecated", next_review_at="",
    ),
    KnowledgeSource(
        source_id="SRC-DRAFT-001",
        title="Черновик нового раздела (draft, не публикуется)",
        author="Демо-медредактор",
        published_at="2026-01-01", updated_at="2026-01-01", version="0.1",
        language="ru", category="справочник",
        url="internal://demo-corpus/draft", status="draft", next_review_at="",
    ),
]

# (source_id, direction, language, text, page)
SEED_CHUNKS = [
    ("SRC-HT-001", "blood_pressure", "ru",
     "Артериальная гипертензия — это состояние, при котором артериальное давление устойчиво повышено. "
     "Демонстрационный ориентир для чтения домашних измерений: давление 140/90 мм рт. ст. и выше рассматривают как повод обсудить ситуацию с врачом. "
     "Показатели нужно оценивать в динамике: измерение проводят в спокойной обстановке, сидя, после пяти минут отдыха, манжета — на уровне сердца.", 1),
    ("SRC-HT-001", "blood_pressure", "ru",
     "Систолическое давление — это давление в момент сокращения сердца, диастолическое — в момент расслабления. "
     "Для информационной ориентировки полезно вести дневник давления: дата, время, верхнее и нижнее значение, пульс, условия измерения. "
     "Дневник помогает врачу оценить картину; сам по себе он не является диагнозом.", 2),
    ("SRC-HT-001", "blood_pressure", "ru",
     "Разница между систолическим и диастолическим давлением называется пульсовым давлением. "
     "Обычно информационные материалы называют ориентировочно приемлемой разницу около 30–50 мм рт. ст. "
     "Если разница заметно выходит за эти пределы или давление сильно колеблется от измерения к измерению — этот вопрос стоит обсудить с врачом.", 3),
    ("SRC-IHD-001", "ihd", "ru",
     "Ишемическая болезнь сердца связана с несоответствием между потребностью миокарда в кислороде и его доставкой по коронарным артериям. "
     "Информационные материалы описывают типичные проявления стенокардии: дискомфорт или боль за грудиной, часто провоцируемые нагрузкой и уменьшающиеся в покое. "
     "Любая новая или изменившаяся боль в груди требует обращения к врачу для очной оценки.", 1),
    ("SRC-IHD-001", "ihd", "ru",
     "К модифицируемым факторам риска ишемической болезни сердца демонстрационные материалы относят курение, повышенное артериальное давление, "
     "дислипидемию, сахарный диабет, избыточный вес и низкую физическую активность. "
     "К немодифицируемым — возраст, пол и семейный анамнез. Коррекция факторов риска обсуждается индивидуально с врачом.", 2),
    ("SRC-ARR-001", "arrhythmia", "ru",
     "Аритмия — это нарушение частоты, ритмичности или последовательности сокращений сердца. "
     "Демонстрационный материал описывает распространённые жалобы: ощущение перебоев, «замирания» сердца, учащённое или редкое сердцебиение. "
     "Информационная оценка эпизода начинается с описания: когда началось, сколько длилось, как ощущалось, что было перед этим.", 1),
    ("SRC-ARR-001", "arrhythmia", "ru",
     "Для документирования нарушений ритма в клинической практике применяют ЭКГ, холтеровское мониторирование и другие методы обследования — их назначает врач. "
     "Домашние пульсометры и фитнес-браслеты дают ориентировочную частоту пульса и не заменяют ЭКГ-диагностику. "
     "Эпизоды с головокружением, предобморочным состоянием или болью в груди требуют неотложной оценки.", 2),
    ("SRC-HF-001", "heart_failure", "ru",
     "Сердечная недостаточность — это состояние, при котором сердце не обеспечивает кровообращение, достаточное для потребностей организма. "
     "Демонстрационный материал перечисляет типичные признаки: одышка при нагрузке или в покое, отёки ног, быстрая утомляемость, "
     "необходимость спать на возвышении из-за нехватки воздуха. Эти признаки обсуждают с врачом для выяснения причины.", 1),
    ("SRC-HF-001", "heart_failure", "ru",
     "При сердечной недостаточности в информационных материалах обычно подчёркивают важность ежедневного контроля веса: "
     "быстрая прибавка массы тела за несколько дней может отражать задержку жидкости и является поводом связаться с врачом. "
     "Потребление жидкости и соли обсуждается индивидуально с лечащим врачом.", 2),
    ("SRC-GEN-001-EN", "blood_pressure", "en",
     "Blood pressure is recorded as systolic over diastolic pressure in millimetres of mercury. "
     "Demo reference note: readings at or above 140/90 mm Hg are commonly used as a threshold to discuss further evaluation with a clinician. "
     "Home measurements should be taken seated, after five minutes of rest, with the cuff at heart level.", 1),
    ("SRC-GEN-001-EN", "blood_pressure", "en",
     "A blood pressure diary typically includes date, time, systolic and diastolic values, pulse and measurement conditions. "
     "This information supports clinician review; a diary alone is not a diagnosis. Demo educational content.", 2),
    # deprecated-источник: должен исключаться из поиска (AC-07)
    ("SRC-OLD-001", "blood_pressure", "ru",
     "Устаревший текст о давлении: здесь старые пороговые значения, которые больше не действуют. "
     "Этот чанк существует, чтобы тест AC-07 проверял исключение deprecated-источников из выдачи.", 1),
    # draft-источник: тоже исключается
    ("SRC-DRAFT-001", "other", "ru",
     "Черновой текст общего раздела: материал ещё не утверждён медицинским редактором и не должен появляться в ответах бота.", 1),
]
