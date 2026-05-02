"""Обёртка над sentence-transformers для модели intfloat/multilingual-e5-small."""

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import EMBEDDING_MODEL
from app.core.exceptions import EmbeddingError
from app.core.logger import logger


class Embedder:
    """Кодирование текстов в векторы с помощью e5-модели.

    Для моделей семейства intfloat/e5 обязательны префиксы:
    - ``"query: "`` для поисковых запросов
    - ``"passage: "`` для документов / фрагментов корпуса

    Args:
        model_name: Идентификатор модели на HuggingFace.
    """

    def __init__(self, model_name: str | None = None) -> None:
        name = model_name or EMBEDDING_MODEL
        logger.info("Loading embedding model: %s", name)
        try:
            self._model = SentenceTransformer(name)
            self._dim: int = self._model.get_embedding_dimension()
        except Exception as exc:
            raise EmbeddingError(
                f"Не удалось загрузить модель эмбеддингов '{name}'. "
                "Проверьте подключение к интернету (модель скачивается при первом запуске).",
                detail=str(exc),
            ) from exc
        logger.info("Embedding model loaded, dim=%d", self._dim)

    @property
    def dimension(self) -> int:
        """Размерность выходного вектора."""
        return self._dim

    # -- Кодирование одного текста -----------------------------------------

    def encode_query(self, text: str) -> np.ndarray:
        """Закодировать поисковый запрос (добавляет префикс ``query:``)."""
        try:
            return self._model.encode(f"query: {text}", normalize_embeddings=True)
        except Exception as exc:
            raise EmbeddingError(
                "Ошибка при кодировании запроса. Попробуйте другой текст.",
                detail=str(exc),
            ) from exc

    def encode_document(self, text: str) -> np.ndarray:
        """Закодировать документ / фрагмент (добавляет префикс ``passage:``)."""
        try:
            return self._model.encode(f"passage: {text}", normalize_embeddings=True)
        except Exception as exc:
            raise EmbeddingError(
                "Ошибка при кодировании документа.",
                detail=str(exc),
            ) from exc

    # -- Кодирование батча текстов -----------------------------------------

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Закодировать список поисковых запросов."""
        prefixed = [f"query: {t}" for t in texts]
        try:
            return self._model.encode(prefixed, normalize_embeddings=True)
        except Exception as exc:
            raise EmbeddingError(
                "Ошибка при кодировании запросов.",
                detail=str(exc),
            ) from exc

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Закодировать список документов / фрагментов."""
        prefixed = [f"passage: {t}" for t in texts]
        try:
            return self._model.encode(prefixed, normalize_embeddings=True)
        except Exception as exc:
            raise EmbeddingError(
                "Ошибка при кодировании документов.",
                detail=str(exc),
            ) from exc
