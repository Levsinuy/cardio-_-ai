"""Чанкинг (ТЗ §4 «Индексация и чанкинг»).

Правила из ТЗ:
- размер чанка 500–800 токенов (стартовое значение), перекрытие 100 токенов, границы 100–1000;
- не разрывать таблицы, списки, формулы и шкалы без сохранения структуры;
- сохранить заголовки и структуру документа (заголовок-«путь» прикрепляется к чанку).

Токен здесь ≈ слово (MVP); при переходе на продакшн-пайплайн используется
tiktoken-подсчёт для выбранной embedding-модели.
"""

from __future__ import annotations

import re

_HEADING = re.compile(r"^(#{1,6}\s+.+|Chapter\s+\d+.+|Раздел\s+\d+.+)$", re.IGNORECASE)
_LIST_LINE = re.compile(r"^\s*([•\-\*–]|\d+[.)]\s|[a-z]\)\s|[ivx]+\.\s)", re.IGNORECASE)
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")


def count_tokens(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _is_atomic(line: str) -> bool:
    """Строки списков и таблиц не разрываются внутри блока."""
    return bool(_TABLE_LINE.match(line) or _LIST_LINE.match(line) or (line.strip().startswith("Формула:") or line.strip().startswith("Шкала:")))


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-ZА-ЯЁ0-9•\-\"«(])", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    chunk_size: int = 650,
    overlap: int = 100,
    min_tokens: int = 100,
    max_tokens: int = 1000,
) -> list[dict]:
    """Возвращает [{text, heading, page}]. Заголовки-пути сохраняются; страницы
    проставляются из маркеров «[[page:N]]», если они есть в тексте."""
    chunks: list[dict] = []
    if not text or not text.strip():
        return chunks

    lines = text.splitlines()
    heading_path: list[str] = []
    page = 1
    blocks: list[tuple[str, list[str], int]] = []  # (text, headings, page)

    buf: list[str] = []
    buf_tokens = 0
    buf_atomic = False

    def flush():
        nonlocal buf, buf_tokens, buf_atomic
        if buf:
            blocks.append(("\n".join(buf).strip(), list(heading_path), page))
            buf, buf_tokens, buf_atomic = [], 0, False

    for line in lines:
        m = re.search(r"\[\[page:(\d+)\]\]", line)
        if m:
            page = int(m.group(1))
            line = re.sub(r"\[\[page:\d+\]\]", "", line)
        if not line.strip():
            continue
        stripped = line.strip()
        if _HEADING.match(stripped):
            flush()
            heading_path = [stripped.lstrip("#").strip()]
            continue
        line_atomic = _is_atomic(line)
        # Начало атомарного блока закрывает предыдущий буфер — блоки не смешиваются
        if line_atomic and not buf_atomic:
            flush()
        if buf_tokens + count_tokens(line) > max_tokens and buf:
            flush()
        if line_atomic:
            buf.append(line)
            buf_tokens += count_tokens(line)
            buf_atomic = True
            # Атомарный блок целиком в один чанк (таблица/список не разрываются)
            if buf_tokens >= chunk_size:
                flush()
        else:
            for sent in _split_sentences(line):
                st = count_tokens(sent)
                if buf_atomic:
                    flush()
                if buf_tokens + st > chunk_size and buf_tokens >= min_tokens:
                    flush()
                if st > max_tokens:
                    # Разбиваем слишком длинное предложение по словам
                    words = sent.split()
                    piece = []
                    pt = 0
                    for w in words:
                        if pt + 1 > max_tokens and piece:
                            blocks.append((" ".join(piece), list(heading_path), page))
                            piece, pt = [], 0
                        piece.append(w)
                        pt += 1
                    blocks.append((" ".join(piece), list(heading_path), page))
                else:
                    buf.append(sent)
                    buf_tokens += st

    flush()

    # Сборка чанков с перекрытием
    for text_b, headings, page_b in blocks:
        bt = count_tokens(text_b)
        if bt <= chunk_size + overlap // 2:
            prefix = " > ".join(headings) if headings else ""
            chunks.append({
                "text": f"{prefix}\n{text_b}".strip(),
                "heading": " > ".join(headings),
                "page": page_b,
            })
            continue
        sentences = _split_sentences(text_b)
        window: list[str] = []
        wt = 0
        tail: list[str] = []
        for sent in sentences:
            st = count_tokens(sent)
            if wt + st > chunk_size and window:
                prefix = " > ".join(headings) if headings else ""
                chunks.append({
                    "text": f"{prefix}\n" + " ".join(window),
                    "heading": " > ".join(headings),
                    "page": page_b,
                })
                # Перекрытие: последние ~overlap токенов предыдущего окна
                tail = []
                tt = 0
                for s in reversed(window):
                    stt = count_tokens(s)
                    if tt + stt > overlap:
                        break
                    tail.insert(0, s)
                    tt += stt
                window = list(tail)
                wt = tt
            window.append(sent)
            wt += st
        if window:
            prefix = " > ".join(headings) if headings else ""
            chunks.append({
                "text": f"{prefix}\n" + " ".join(window),
                "heading": " > ".join(headings),
                "page": page_b,
            })

    return chunks
