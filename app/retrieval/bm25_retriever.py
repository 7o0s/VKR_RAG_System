"""BM25 поиск с лемматизацией через pymystem3.

Индексация корпуса — быстрая regex-токенизация (lowercase + split).
Лемматизация через Mystem — только для поисковых запросов (они короткие).
"""

import re
from dataclasses import dataclass

from pymystem3 import Mystem
from rank_bm25 import BM25Okapi

from app.core.config import TOP_K
from app.core.exceptions import IndexNotReadyError
from app.core.logger import logger

# Стоп-слова — служебные, не несущие смысла для поиска
_STOP_WORDS: set[str] = {
    "и", "в", "на", "с", "по", "для", "из", "к", "от", "до",
    "за", "при", "без", "под", "над", "о", "об", "а", "но",
    "не", "ни", "что", "как", "или", "то", "это", "так",
    "же", "бы", "ли", "во", "со", "ко",
    "наименование", "единица", "измерения", "предложения",
    "поставщиков", "материал", "работа", "руб", "нет",
}

# Символы, которые нужно заменить на текст перед токенизацией
_SYMBOL_MAP: dict[str, str] = {
    "∅": " диаметр ",
    "Ø": " диаметр ",
    "ø": " диаметр ",
    "№": " номер ",
}

# Паттерн для извлечения токенов: слова (кириллица/латиница) и числа
_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+(?:\.[0-9]+)?", re.IGNORECASE)


@dataclass
class BM25Result:
    """Один результат BM25-поиска."""

    doc_id: str
    text: str
    metadata: dict
    score: float


def _normalize(text: str) -> str:
    """Заменить спецсимволы и привести к нижнему регистру."""
    text = text.lower()
    for sym, replacement in _SYMBOL_MAP.items():
        text = text.replace(sym, replacement)
    return text


def _fast_tokenize(text: str) -> list[str]:
    """Быстрая токенизация через regex (без лемматизации).

    Используется для индексации корпуса — скорость критична.
    """
    text = _normalize(text)
    tokens = _TOKEN_RE.findall(text)
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]


class BM25Retriever:
    """BM25 поиск по корпусу с лемматизацией русского языка.

    Индексация: быстрая regex-токенизация.
    Поиск: лемматизация запроса через pymystem3 + поиск по исходным формам.

    Args:
        documents: Список документов (объекты с полями id, text, metadata).
    """

    def __init__(self, documents: list | None = None) -> None:
        self._mystem = Mystem()
        self._doc_ids: list[str] = []
        self._doc_texts: list[str] = []
        self._doc_metadatas: list[dict] = []
        self._bm25: BM25Okapi | None = None

        if documents:
            self.index(documents)

    def _lemmatize_query(self, text: str) -> list[str]:
        """Лемматизировать поисковый запрос через Mystem.

        При ошибке Mystem (сеть, бинарник) -- fallback на regex-токенизацию.
        """
        text = _normalize(text)
        try:
            lemmas = self._mystem.lemmatize(text)
        except Exception:
            logger.warning("Mystem lemmatization failed, falling back to regex tokenization")
            return _fast_tokenize(text)

        tokens: list[str] = []
        for lemma in lemmas:
            token = lemma.strip()
            if not token or token in _STOP_WORDS:
                continue
            if len(token) <= 1 and not token.isdigit():
                continue
            if not _TOKEN_RE.fullmatch(token):
                continue
            tokens.append(token)
        return tokens

    def index(self, documents: list) -> None:
        """Проиндексировать набор документов.

        Args:
            documents: Список объектов с полями id, text, metadata.
        """
        logger.info("BM25: индексация %d документов...", len(documents))

        self._doc_ids = [doc.id for doc in documents]
        self._doc_texts = [doc.text for doc in documents]
        self._doc_metadatas = [doc.metadata for doc in documents]

        tokenized_corpus = [_fast_tokenize(text) for text in self._doc_texts]

        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.info("BM25: индексация завершена")

    def search(self, query: str, top_k: int | None = None) -> list[BM25Result]:
        """Найти top-k документов по текстовому запросу.

        Запрос лемматизируется через Mystem, затем к леммам добавляются
        исходные формы слов — чтобы матчить и леммы, и словоформы в корпусе.

        Args:
            query: Поисковый запрос на русском языке.
            top_k: Количество результатов. По умолчанию из конфига.

        Returns:
            Список BM25Result, отсортированный по убыванию score.
        """
        if self._bm25 is None:
            raise IndexNotReadyError(
                "BM25-индекс не построен. Проиндексируйте корпус: "
                "python app/processing/index_documents.py",
            )

        k = top_k or TOP_K

        # Леммы запроса
        lemma_tokens = self._lemmatize_query(query)
        # Исходные токены запроса (без лемматизации)
        raw_tokens = _fast_tokenize(query)
        # Объединяем: леммы + оригиналы (без дублей)
        query_tokens = list(dict.fromkeys(lemma_tokens + raw_tokens))

        logger.info("BM25 запрос: '%s' -> токены: %s", query, query_tokens)

        scores = self._bm25.get_scores(query_tokens)

        # Индексы top-k по убыванию score
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]

        results: list[BM25Result] = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append(BM25Result(
                    doc_id=self._doc_ids[idx],
                    text=self._doc_texts[idx],
                    metadata=self._doc_metadatas[idx],
                    score=float(scores[idx]),
                ))

        logger.info("BM25: найдено %d результатов (top_k=%d)", len(results), k)
        return results
