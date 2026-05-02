"""Загрузка текстового корпуса из data/corpus/corpus.json."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import CORPUS_DIR
from app.core.exceptions import CorpusError
from app.core.logger import logger


@dataclass
class Document:
    """Один документ корпуса."""

    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def load_corpus(corpus_path: Path | None = None) -> list[Document]:
    """Загрузить корпус из JSON-файла.

    Args:
        corpus_path: Путь к corpus.json. По умолчанию -- data/corpus/corpus.json.

    Returns:
        Список документов.

    Raises:
        CorpusError: Если файл не найден, повреждён или имеет неверный формат.
    """
    path = corpus_path or (CORPUS_DIR / "corpus.json")

    if not path.exists():
        raise CorpusError(
            f"Файл корпуса не найден: {path}. "
            "Сначала сгенерируйте корпус: python tools/csv_to_corpus.py",
        )

    logger.info("Loading corpus from %s", path)

    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        raise CorpusError(
            f"Файл корпуса поврежден (невалидный JSON): {path}",
            detail=str(exc),
        ) from exc
    except OSError as exc:
        raise CorpusError(
            f"Не удалось прочитать файл корпуса: {path}",
            detail=str(exc),
        ) from exc

    if not isinstance(raw, list) or not raw:
        raise CorpusError(
            "Файл корпуса пуст или имеет неверный формат "
            "(ожидается непустой JSON-массив).",
        )

    try:
        docs = [
            Document(id=item["id"], text=item["text"], metadata=item.get("metadata", {}))
            for item in raw
        ]
    except (KeyError, TypeError) as exc:
        raise CorpusError(
            "Неверный формат документа в корпусе. "
            "Каждый элемент должен содержать поля 'id' и 'text'.",
            detail=str(exc),
        ) from exc

    logger.info("Corpus loaded: %d documents", len(docs))
    return docs
