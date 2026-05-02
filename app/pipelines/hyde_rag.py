"""HyDE Advanced RAG — пайплайн с генерацией гипотетического документа.

Поток: запрос -> LLM генерирует гипотетический документ ->
       embedding гипотетического документа -> гибридный поиск (dense + BM25) ->
       LLM-based реранкинг -> постобработка контекста
       (фильтрация дубликатов, lost-in-the-middle) -> LLM -> ответ.
"""

from app.core.config import BM25_WEIGHT, DENSE_WEIGHT, TOP_K
from app.core.logger import logger
from app.generation.llm_client import LLMClient
from app.generation.prompts import (
    HYDE_SYSTEM,
    HYDE_USER_TEMPLATE,
    get_estimate_prompts,
)
from app.pipelines.base import PipelineResult, RAGPipeline
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.embedder import Embedder
from app.retrieval.reranker import RerankResult, Reranker
from app.retrieval.vector_store import VectorStore


class HyDERAGPipeline(RAGPipeline):
    """HyDE Advanced RAG — пайплайн с генерацией гипотетического документа.

    Предпоисковая оптимизация:
    - HyDE: LLM генерирует гипотетический документ-ответ, его эмбеддинг
      используется для dense-поиска вместо эмбеддинга запроса.

    Постпоисковая оптимизация:
    - LLM-based реранкинг результатов.
    - Фильтрация дубликатов по Jaccard-сходству.
    - Lost-in-the-middle: важное в начало и конец промпта.

    Args:
        embedder: Экземпляр Embedder.
        vector_store: Экземпляр VectorStore (проиндексированный).
        bm25_retriever: Экземпляр BM25Retriever (проиндексированный).
        reranker: Экземпляр Reranker.
        llm_client: Экземпляр LLMClient.
        top_k: Количество финальных фрагментов для контекста.
        rerank_candidates: Сколько кандидатов подать на реранкинг.
    """

    name = "hyde_rag"

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        reranker: Reranker,
        llm_client: LLMClient,
        top_k: int | None = None,
        rerank_candidates: int | None = None,
    ) -> None:
        super().__init__()
        self._embedder = embedder
        self._store = vector_store
        self._bm25 = bm25_retriever
        self._reranker = reranker
        self._llm = llm_client
        self._top_k = top_k or TOP_K
        self._rerank_candidates = rerank_candidates or self._top_k * 2

    # ── Основной поток ────────────────────────────────────────────

    def _run(self, query: str, *, output_format: str = "text") -> PipelineResult:
        """HyDE RAG: гипотетический документ -> гибрид -> реранкинг -> генерация."""
        logger.info("HyDE: запрос '%s', top_k=%d", query, self._top_k)

        # 1. Генерация гипотетического документа через LLM
        hyp_doc = self._generate_hypothetical_doc(query)

        # 2. Гибридный поиск: dense по HyDE-эмбеддингу + BM25 по запросу
        candidates = self._hybrid_search(query, hyp_doc)

        # 3. LLM-based реранкинг лучших кандидатов
        rerank_count = min(len(candidates), self._rerank_candidates)
        reranked = self._reranker.rerank(
            query, candidates[:rerank_count], top_k=self._top_k,
        )
        # Реранкер — 1 пакетный вызов LLM
        self._api_calls += 1

        # 4. Постобработка: дедупликация + lost-in-the-middle
        deduped = _deduplicate(reranked)
        final = _lost_in_middle_reorder(deduped)

        # 5. Генерация финального ответа (промпт зависит от формата)
        context_parts: list[str] = []
        sources: list[dict] = []
        for item in final:
            context_parts.append(item.text)
            score = item.relevance_score / 10.0  # 1-10 -> 0-1
            sources.append(self._build_source(item.doc_id, item.text, score))

        context = "\n\n".join(context_parts)
        system, template = get_estimate_prompts(output_format)
        prompt = template.format(query=query, context=context)
        response = self._llm.generate(prompt=prompt, system_prompt=system)
        self._track_llm_call(response.prompt_tokens, response.completion_tokens)

        logger.info(
            "HyDE: ответ получен, %d источников, %d токенов генерации",
            len(sources), response.total_tokens,
        )

        return PipelineResult(
            answer=response.text, sources=sources,
            generation_prompt=prompt, generation_system=system,
        )

    # ── Шаг 1: генерация гипотетического документа ────────────────

    def _generate_hypothetical_doc(self, query: str) -> str:
        """Попросить LLM сгенерировать гипотетический документ-ответ.

        Гипотетический документ имитирует формат записи из корпуса
        поставщиков — это улучшает семантический поиск, т.к. эмбеддинг
        «ответа» ближе к реальным документам, чем эмбеддинг «вопроса».
        """
        prompt = HYDE_USER_TEMPLATE.format(query=query)
        response = self._llm.generate(
            prompt=prompt,
            system_prompt=HYDE_SYSTEM,
            temperature=0.7,
        )
        self._track_llm_call(response.prompt_tokens, response.completion_tokens)

        logger.info(
            "HyDE: гипотетический документ (%d символов): %.80s...",
            len(response.text), response.text.replace("\n", " "),
        )
        return response.text

    # ── Шаг 2: гибридный поиск с HyDE-эмбеддингом ────────────────

    def _hybrid_search(self, query: str, hyp_doc: str) -> list:
        """Dense по эмбеддингу гипотетического документа + BM25 по запросу.

        В отличие от обычного гибридного поиска, dense-компонент ищет
        не по эмбеддингу запроса, а по эмбеддингу гипотетического документа.
        BM25 по-прежнему использует оригинальный запрос (лексический поиск).

        Returns:
            Список кандидатов с hybrid_score, отсортированный по убыванию.
        """
        fetch_k = self._top_k * 3

        # Dense: embedding гипотетического документа (как passage)
        hyp_vec = self._embedder.encode_document(hyp_doc).tolist()
        dense_results = self._store.search(hyp_vec, top_k=fetch_k)

        # BM25: поиск по оригинальному запросу
        bm25_results = self._bm25.search(query, top_k=fetch_k)

        # Собираем тексты и метаданные
        texts: dict[str, str] = {}
        metas: dict[str, dict] = {}

        dense_scores: dict[str, float] = {}
        for r in dense_results:
            dense_scores[r.doc_id] = 1.0 - r.distance / 2.0  # cosine dist -> sim
            texts[r.doc_id] = r.text
            metas[r.doc_id] = r.metadata

        bm25_scores: dict[str, float] = {}
        for r in bm25_results:
            bm25_scores[r.doc_id] = r.score
            texts.setdefault(r.doc_id, r.text)
            metas.setdefault(r.doc_id, r.metadata)

        # Min-max нормализация
        dense_norm = _min_max_normalize(dense_scores)
        bm25_norm = _min_max_normalize(bm25_scores)

        # Слияние с весами
        all_ids = set(dense_norm.keys()) | set(bm25_norm.keys())
        candidates: list[_HybridCandidate] = []
        for doc_id in all_ids:
            d = dense_norm.get(doc_id, 0.0)
            b = bm25_norm.get(doc_id, 0.0)
            hybrid = DENSE_WEIGHT * d + BM25_WEIGHT * b
            candidates.append(_HybridCandidate(
                doc_id=doc_id,
                text=texts[doc_id],
                metadata=metas[doc_id],
                hybrid_score=round(hybrid, 4),
            ))

        candidates.sort(key=lambda c: c.hybrid_score, reverse=True)

        logger.info(
            "HyDE hybrid: dense=%d + bm25=%d -> %d уникальных кандидатов",
            len(dense_results), len(bm25_results), len(candidates),
        )
        return candidates


# ── Внутренние структуры данных ───────────────────────────────────


class _HybridCandidate:
    """Кандидат после слияния dense + BM25 (для передачи в реранкер).

    Реранкер ожидает объекты с атрибутами doc_id, text, metadata.
    """

    __slots__ = ("doc_id", "text", "metadata", "hybrid_score")

    def __init__(
        self, doc_id: str, text: str, metadata: dict, hybrid_score: float,
    ) -> None:
        self.doc_id = doc_id
        self.text = text
        self.metadata = metadata
        self.hybrid_score = hybrid_score


# ── Утилиты постобработки ─────────────────────────────────────────


def _deduplicate(
    results: list[RerankResult], threshold: float = 0.85,
) -> list[RerankResult]:
    """Удалить почти дублирующиеся фрагменты по Jaccard-сходству слов.

    Args:
        results: Отсортированные по релевантности результаты.
        threshold: Порог Jaccard-сходства (>= -> считать дубликатом).

    Returns:
        Список без дубликатов, порядок сохранён.
    """
    if not results:
        return results

    kept: list[RerankResult] = []
    kept_words: list[set[str]] = []

    for r in results:
        words = set(r.text.lower().split())
        is_dup = False
        for existing in kept_words:
            if not words or not existing:
                continue
            intersection = len(words & existing)
            union = len(words | existing)
            if union > 0 and intersection / union >= threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(r)
            kept_words.append(words)

    removed = len(results) - len(kept)
    if removed:
        logger.info("Dedup: убрано %d дубликатов, осталось %d", removed, len(kept))

    return kept


def _lost_in_middle_reorder(results: list[RerankResult]) -> list[RerankResult]:
    """Переупорядочить: важное в начало и конец, менее важное — в середину.

    LLM лучше воспринимают информацию в начале и конце контекстного окна
    (Liu et al., "Lost in the Middle", 2023).

    Стратегия: нечётные позиции -> начало, чётные -> конец (обратный порядок).

    Пример: [1, 2, 3, 4, 5] -> [1, 3, 5, 4, 2]
    """
    if len(results) <= 2:
        return list(results)

    start = results[::2]    # [1, 3, 5]
    end = results[1::2]     # [2, 4]
    end = list(reversed(end))

    return start + end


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
