"""Обёртка над ChromaDB -- персистентное векторное хранилище."""

from dataclasses import dataclass

import chromadb

from app.core.config import CHROMA_PERSIST_DIR
from app.core.exceptions import VectorStoreError
from app.core.logger import logger


@dataclass
class SearchResult:
    """Один результат поиска."""

    doc_id: str
    text: str
    metadata: dict
    distance: float


class VectorStore:
    """Персистентное векторное хранилище на ChromaDB.

    Args:
        collection_name: Имя коллекции (3-512 символов, [a-zA-Z0-9._-]).
        persist_dir: Путь к директории хранилища. По умолчанию из конфига.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        persist_dir: str | None = None,
    ) -> None:
        path = persist_dir or CHROMA_PERSIST_DIR
        logger.info("ChromaDB: persist_dir=%s, collection=%s", path, collection_name)

        try:
            self._client = chromadb.PersistentClient(path=path)
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Не удалось подключиться к ChromaDB (путь: {path}). "
                "Проверьте, что директория существует и доступна для записи.",
                detail=str(exc),
            ) from exc

        logger.info(
            "Collection '%s' ready, documents: %d",
            collection_name,
            self._collection.count(),
        )

    @property
    def count(self) -> int:
        """Количество документов в коллекции."""
        return self._collection.count()

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict] | None = None,
    ) -> None:
        """Добавить документы с эмбеддингами и метаданными."""
        try:
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(
                "Ошибка при добавлении документов в ChromaDB.",
                detail=str(exc),
            ) from exc
        logger.info("Added %d documents, total: %d", len(ids), self.count)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Найти top-k ближайших документов по вектору запроса."""
        if self.count == 0:
            raise VectorStoreError(
                "База данных пуста. Проиндексируйте корпус перед поиском: "
                "python app/processing/index_documents.py",
            )

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self.count),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(
                "Ошибка при поиске в ChromaDB.",
                detail=str(exc),
            ) from exc

        items: list[SearchResult] = []
        for doc_id, text, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            items.append(SearchResult(
                doc_id=doc_id,
                text=text,
                metadata=meta or {},
                distance=dist,
            ))

        logger.info("Search: top_k=%d, found=%d", top_k, len(items))
        return items

    def clear(self) -> None:
        """Удалить все документы из коллекции."""
        try:
            all_ids = self._collection.get()["ids"]
            if all_ids:
                self._collection.delete(ids=all_ids)
        except Exception as exc:
            raise VectorStoreError(
                "Ошибка при очистке коллекции ChromaDB.",
                detail=str(exc),
            ) from exc
        logger.info("Collection cleared, documents: %d", self.count)
