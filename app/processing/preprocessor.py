"""Очистка и нормализация текста документов."""

import re

from app.core.logger import logger


def clean_text(text: str) -> str:
    """Очистить текст: лишние пробелы, пустые строки, пробелы по краям строк.

    Args:
        text: Исходный текст.

    Returns:
        Нормализованный текст.
    """
    # Убрать пробелы по краям каждой строки
    lines = [line.strip() for line in text.splitlines()]

    # Схлопнуть подряд идущие пустые строки в одну
    cleaned: list[str] = []
    prev_empty = False
    for line in lines:
        if not line:
            if not prev_empty:
                cleaned.append("")
            prev_empty = True
        else:
            cleaned.append(line)
            prev_empty = False

    result = "\n".join(cleaned).strip()

    # Множественные пробелы внутри строки → один
    result = re.sub(r"[ \t]{2,}", " ", result)

    return result


def preprocess_documents(
    docs: list,  # list[Document], но не импортируем чтобы избежать цикла
) -> list:
    """Применить очистку ко всем документам корпуса (in-place).

    Args:
        docs: Список Document.

    Returns:
        Тот же список с очищенными текстами.
    """
    changed = 0
    for doc in docs:
        original = doc.text
        doc.text = clean_text(doc.text)
        if doc.text != original:
            changed += 1

    logger.info("Предобработка: %d из %d документов изменены", changed, len(docs))
    return docs
