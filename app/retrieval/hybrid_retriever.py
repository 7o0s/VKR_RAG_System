"""Гибридный поиск: dense (ChromaDB) + BM25 с нормализацией и взвешиванием."""

from dataclasses import dataclass

from app.core.config import BM25_WEIGHT, DENSE_WEIGHT, TOP_K
from app.core.logger import logger
from app.retrieval.bm25_retriever import BM25Result, BM25Retriever
from app.retrieval.embedder import Embedder
from app.retrieval.vector_store import SearchResult, VectorStore


@dataclass
class HybridResult:
    """Один результат гибридного поиска."""

    doc_id: str
    text: str
    metadata: dict
    dense_score: float   # нормализованный [0, 1]
    bm25_score: float    # нормализованный [0, 1]
    hybrid_score: float  # взвешенная сумма


class HybridRetriever:
    """Гибридный поиск: объединение dense и BM25 результатов.

    Стратегия:
    1. Получить top-N кандидатов от каждого метода (N > top_k для лучшего покрытия).
    2. Min-max нормализовать скоры каждого метода в [0, 1].
    3. Объединить по doc_id, вычислить hybrid_score = dense_weight * dense + bm25_weight * bm25.
    4. Отсортировать по hybrid_score, вернуть top_k.

    Args:
        embedder: Экземпляр Embedder.
        vector_store: Экземпляр VectorStore (проиндексированный).
        bm25_retriever: Экземпляр BM25Retriever (проиндексированный).
        dense_weight: Вес dense-поиска. По умолчанию из конфига.
        bm25_weight: Вес BM25-поиска. По умолчанию из конфига.
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25 = bm25_retriever
        self._dense_weight = dense_weight if dense_weight is not None else DENSE_WEIGHT
        self._bm25_weight = bm25_weight if bm25_weight is not None else BM25_WEIGHT

        logger.info(
            "HybridRetriever: dense_weight=%.2f, bm25_weight=%.2f",
            self._dense_weight,
            self._bm25_weight,
        )

    def search(self, query: str, top_k: int | None = None) -> list[HybridResult]:
        """Гибридный поиск по запросу.

        Args:
            query: Поисковый запрос.
            top_k: Количество финальных результатов.

        Returns:
            Список HybridResult, отсортированный по убыванию hybrid_score.
        """
        k = top_k or TOP_K
        # Берём больше кандидатов от каждого метода для лучшего покрытия
        fetch_k = k * 3

        # ── Dense поиск ──────────────────────────────────────────
        query_vec = self._embedder.encode_query(query).tolist()
        dense_results = self._vector_store.search(query_vec, top_k=fetch_k)

        # ── BM25 поиск ───────────────────────────────────────────
        bm25_results = self._bm25.search(query, top_k=fetch_k)

        # ── Нормализация dense ───────────────────────────────────
        # ChromaDB cosine distance: 0 = идентичны, 2 = противоположны
        # Конвертируем в similarity: 1 - distance/2 → [0, 1]
        dense_scores: dict[str, float] = {}
        dense_texts: dict[str, str] = {}
        dense_metas: dict[str, dict] = {}

        for r in dense_results:
            similarity = 1.0 - r.distance / 2.0
            dense_scores[r.doc_id] = similarity
            dense_texts[r.doc_id] = r.text
            dense_metas[r.doc_id] = r.metadata

        dense_scores = _min_max_normalize(dense_scores)

        # ── Нормализация BM25 ────────────────────────────────────
        bm25_scores: dict[str, float] = {}
        bm25_texts: dict[str, str] = {}
        bm25_metas: dict[str, dict] = {}

        for r in bm25_results:
            bm25_scores[r.doc_id] = r.score
            bm25_texts[r.doc_id] = r.text
            bm25_metas[r.doc_id] = r.metadata

        bm25_scores = _min_max_normalize(bm25_scores)

        # ── Объединение ──────────────────────────────────────────
        all_doc_ids = set(dense_scores.keys()) | set(bm25_scores.keys())

        results: list[HybridResult] = []
        for doc_id in all_doc_ids:
            d_score = dense_scores.get(doc_id, 0.0)
            b_score = bm25_scores.get(doc_id, 0.0)
            hybrid = self._dense_weight * d_score + self._bm25_weight * b_score

            text = dense_texts.get(doc_id) or bm25_texts.get(doc_id, "")
            meta = dense_metas.get(doc_id) or bm25_metas.get(doc_id, {})

            results.append(HybridResult(
                doc_id=doc_id,
                text=text,
                metadata=meta,
                dense_score=round(d_score, 4),
                bm25_score=round(b_score, 4),
                hybrid_score=round(hybrid, 4),
            ))

        results.sort(key=lambda r: r.hybrid_score, reverse=True)
        results = results[:k]

        logger.info(
            "Hybrid: dense=%d + bm25=%d кандидатов → %d уникальных → top_%d",
            len(dense_results),
            len(bm25_results),
            len(all_doc_ids),
            len(results),
        )

        return results


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Min-max нормализация значений в [0, 1]."""
    if not scores:
        return scores

    values = list(scores.values())
    min_val = min(values)
    max_val = max(values)
    span = max_val - min_val

    if span == 0:
        return {k: 1.0 for k in scores}

    return {k: (v - min_val) / span for k, v in scores.items()}
