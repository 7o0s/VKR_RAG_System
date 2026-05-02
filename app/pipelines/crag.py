"""CRAG (Corrective RAG) -- самокорректирующийся RAG-пайплайн.

Поток: запрос -> гибридный поиск + реранкинг ->
       LLM-оценщик уверенности для каждого документа ->
       корректирующие действия:
         - ВЫСОКАЯ  -> передать в генерацию
         - НИЗКАЯ   -> отбросить, переформулировать запрос, повторный поиск
         - НЕОПРЕДЕЛ. -> декомпозиция на части, повторная оценка, собрать
                         контекст из высокоуверенных частей
       -> генерация ответа.
"""

import re
from enum import Enum

from app.core.config import BM25_WEIGHT, DENSE_WEIGHT, TOP_K
from app.core.logger import logger
from app.generation.llm_client import LLMClient
from app.generation.prompts import (
    CRAG_CONFIDENCE_SYSTEM,
    CRAG_CONFIDENCE_USER_TEMPLATE,
    REFORMULATE_SYSTEM,
    REFORMULATE_USER_TEMPLATE,
    get_estimate_prompts,
)
from app.pipelines.base import PipelineResult, RAGPipeline
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.embedder import Embedder
from app.retrieval.reranker import RerankResult, Reranker
from app.retrieval.vector_store import VectorStore


# ── Уровни уверенности ────────────────────────────────────────────


class Confidence(Enum):
    """Оценка уверенности LLM в релевантности документа."""

    HIGH = "ВЫСОКАЯ"
    LOW = "НИЗКАЯ"
    UNCERTAIN = "НЕОПРЕДЕЛЁННАЯ"


# ── Внутренние структуры ──────────────────────────────────────────


class _Candidate:
    """Кандидат гибридного поиска (для передачи в реранкер).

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


# ── Пайплайн ──────────────────────────────────────────────────────


class CRAGPipeline(RAGPipeline):
    """Corrective RAG -- самокорректирующийся пайплайн.

    Ключевая идея: после поиска LLM-оценщик проверяет каждый документ
    и выбирает стратегию обработки в зависимости от уверенности:

    - ВЫСОКАЯ: документ напрямую отвечает на запрос -> в контекст.
    - НИЗКАЯ: документ бесполезен -> отбросить.
    - НЕОПРЕДЕЛЁННАЯ: документ частично релевантен -> декомпозировать
      на мелкие части (по предложениям поставщиков), повторно оценить
      каждую часть, оставить только высокоуверенные.

    Если все документы LOW -> переформулировать запрос и повторить поиск.

    Args:
        embedder: Экземпляр Embedder.
        vector_store: Экземпляр VectorStore (проиндексированный).
        bm25_retriever: Экземпляр BM25Retriever (проиндексированный).
        reranker: Экземпляр Reranker.
        llm_client: Экземпляр LLMClient.
        top_k: Количество фрагментов для контекста.
        rerank_candidates: Сколько кандидатов подать на реранкинг.
    """

    name = "crag"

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
        """CRAG: поиск -> оценка уверенности -> коррекция -> генерация."""
        logger.info("CRAG: запрос '%s', top_k=%d", query, self._top_k)

        # 1. Гибридный поиск (dense по запросу + BM25) + реранкинг
        reranked = self._search_and_rerank(query)

        # 2. Оценка уверенности для каждого документа
        assessed = self._assess_all(query, reranked)

        high = [doc for doc, c in assessed if c == Confidence.HIGH]
        uncertain = [doc for doc, c in assessed if c == Confidence.UNCERTAIN]
        low_count = sum(1 for _, c in assessed if c == Confidence.LOW)

        logger.info(
            "CRAG confidence: %d HIGH, %d UNCERTAIN, %d LOW",
            len(high), len(uncertain), low_count,
        )

        # 3. Корректирующие действия
        action, context_docs = self._corrective_action(query, high, uncertain)

        # 4. Генерация ответа (промпт зависит от формата)
        context_parts = [doc.text for doc in context_docs]
        sources = [
            self._build_source(doc.doc_id, doc.text, doc.relevance_score / 10.0)
            for doc in context_docs
        ]

        context = "\n\n".join(context_parts) if context_parts else "(контекст не найден)"
        system, template = get_estimate_prompts(output_format)
        prompt = template.format(query=query, context=context)
        response = self._llm.generate(prompt=prompt, system_prompt=system)
        self._track_llm_call(response.prompt_tokens, response.completion_tokens)

        logger.info(
            "CRAG: ответ получен (action=%s, %d источников, %d токенов)",
            action, len(sources), response.total_tokens,
        )

        return PipelineResult(
            answer=response.text, sources=sources,
            generation_prompt=prompt, generation_system=system,
        )

    # ── Поиск + реранкинг ─────────────────────────────────────────

    def _search_and_rerank(self, query: str) -> list[RerankResult]:
        """Гибридный поиск + LLM-реранкинг."""
        candidates = self._hybrid_search(query)
        rerank_count = min(len(candidates), self._rerank_candidates)

        reranked = self._reranker.rerank(
            query, candidates[:rerank_count], top_k=self._top_k,
        )
        self._api_calls += 1  # реранкер — 1 пакетный вызов LLM

        return reranked

    def _hybrid_search(self, query: str) -> list[_Candidate]:
        """Гибридный поиск: dense по эмбеддингу запроса + BM25.

        В отличие от HyDE, dense-поиск использует эмбеддинг
        оригинального запроса (без гипотетического документа).
        """
        fetch_k = self._top_k * 3

        # Dense: embedding запроса
        query_vec = self._embedder.encode_query(query).tolist()
        dense_results = self._store.search(query_vec, top_k=fetch_k)

        # BM25: лексический поиск
        bm25_results = self._bm25.search(query, top_k=fetch_k)

        # Собираем тексты и метаданные
        texts: dict[str, str] = {}
        metas: dict[str, dict] = {}

        dense_scores: dict[str, float] = {}
        for r in dense_results:
            dense_scores[r.doc_id] = 1.0 - r.distance / 2.0
            texts[r.doc_id] = r.text
            metas[r.doc_id] = r.metadata

        bm25_scores: dict[str, float] = {}
        for r in bm25_results:
            bm25_scores[r.doc_id] = r.score
            texts.setdefault(r.doc_id, r.text)
            metas.setdefault(r.doc_id, r.metadata)

        # Min-max нормализация + слияние
        dense_norm = _min_max_normalize(dense_scores)
        bm25_norm = _min_max_normalize(bm25_scores)

        all_ids = set(dense_norm.keys()) | set(bm25_norm.keys())
        candidates: list[_Candidate] = []
        for doc_id in all_ids:
            d = dense_norm.get(doc_id, 0.0)
            b = bm25_norm.get(doc_id, 0.0)
            hybrid = DENSE_WEIGHT * d + BM25_WEIGHT * b
            candidates.append(_Candidate(
                doc_id=doc_id,
                text=texts[doc_id],
                metadata=metas[doc_id],
                hybrid_score=round(hybrid, 4),
            ))

        candidates.sort(key=lambda c: c.hybrid_score, reverse=True)

        logger.info(
            "CRAG hybrid: dense=%d + bm25=%d -> %d unique",
            len(dense_results), len(bm25_results), len(candidates),
        )
        return candidates

    # ── Оценка уверенности ────────────────────────────────────────

    def _assess_all(
        self, query: str, docs: list[RerankResult],
    ) -> list[tuple[RerankResult, Confidence]]:
        """Оценить уверенность LLM в релевантности каждого документа (1 вызов)."""
        texts = [doc.text for doc in docs]
        confidences = self._batch_confidence(query, texts)

        assessed: list[tuple[RerankResult, Confidence]] = []
        for doc, conf in zip(docs, confidences):
            logger.info("  %s -> %s", doc.doc_id, conf.value)
            assessed.append((doc, conf))
        return assessed

    def _batch_confidence(
        self, query: str, texts: list[str],
    ) -> list[Confidence]:
        """Пакетная оценка уверенности — все фрагменты в одном вызове LLM.

        Returns:
            Список Confidence той же длины, что и texts.
        """
        if not texts:
            return []

        count = len(texts)
        # Формируем нумерованный список фрагментов
        parts: list[str] = []
        for i, text in enumerate(texts, 1):
            truncated = text[:500].replace("\n", " ")
            parts.append(f"[{i}] {truncated}")
        fragments = "\n\n".join(parts)

        system = CRAG_CONFIDENCE_SYSTEM.format(count=count)
        prompt = CRAG_CONFIDENCE_USER_TEMPLATE.format(
            query=query, fragments=fragments, count=count,
        )

        try:
            response = self._llm.generate(
                prompt=prompt,
                system_prompt=system,
                temperature=0.0,
                max_tokens=512,
            )
            self._track_llm_call(response.prompt_tokens, response.completion_tokens)

            confidences = _parse_confidences(response.text, count)
            logger.info(
                "CRAG batch confidence: %d фрагментов, распознано %d",
                count, len(confidences),
            )
            return confidences

        except Exception:
            logger.warning("CRAG: batch confidence error, fallback all UNCERTAIN")
            self._api_calls += 1
            return [Confidence.UNCERTAIN] * count

    # ── Корректирующие действия ───────────────────────────────────

    def _corrective_action(
        self,
        query: str,
        high: list[RerankResult],
        uncertain: list[RerankResult],
    ) -> tuple[str, list[RerankResult]]:
        """Выбрать стратегию на основе оценок уверенности.

        Returns:
            Кортеж (название действия, список документов для контекста).
        """
        context_docs: list[RerankResult] = []

        # Высокая уверенность -> сразу в контекст
        context_docs.extend(high)

        # Неопределённая -> декомпозиция на части, повторная оценка
        if uncertain:
            extracted = self._decompose_and_filter(query, uncertain)
            context_docs.extend(extracted)

        # Если контекст набрался -> готово
        if context_docs:
            action = "use_high"
            if uncertain:
                action = "use_high+decompose"
            if not high:
                action = "decompose_only"
            return action, context_docs

        # Все LOW (или decompose ничего не дал) -> переформулировать
        logger.info("CRAG: контекст пуст, переформулирование запроса...")
        retried = self._reformulate_and_retry(query)
        return "reformulate", retried

    def _decompose_and_filter(
        self, query: str, docs: list[RerankResult],
    ) -> list[RerankResult]:
        """Декомпозировать UNCERTAIN-документы и оставить HIGH-части.

        Каждый документ разбивается на логические части (заголовок +
        одно предложение поставщика). Все части оцениваются одним вызовом LLM.
        В контекст попадают только части с HIGH confidence.
        """
        # Собираем все части из всех документов
        all_parts: list[tuple[RerankResult, int, str]] = []  # (doc, idx, text)

        for doc in docs:
            parts = _split_document(doc.text)

            if len(parts) <= 1:
                # Нечего декомпозировать — добавляем как одну часть
                all_parts.append((doc, 0, doc.text))
                continue

            logger.info(
                "  Decompose %s: %d частей", doc.doc_id, len(parts),
            )
            for idx, part in enumerate(parts):
                if len(part.strip()) < 30:
                    continue
                all_parts.append((doc, idx, part))

        if not all_parts:
            return []

        # Пакетная оценка всех частей
        texts = [part_text for _, _, part_text in all_parts]
        confidences = self._batch_confidence(query, texts)

        kept: list[RerankResult] = []
        for (doc, idx, part_text), conf in zip(all_parts, confidences):
            if conf == Confidence.HIGH:
                kept.append(RerankResult(
                    doc_id="%s#%d" % (doc.doc_id, idx),
                    text=part_text,
                    metadata=doc.metadata,
                    original_rank=doc.original_rank,
                    relevance_score=doc.relevance_score,
                ))

        logger.info(
            "CRAG decompose: %d UNCERTAIN docs -> %d parts -> %d high-confidence",
            len(docs), len(all_parts), len(kept),
        )
        return kept

    # ── Переформулирование ────────────────────────────────────────

    def _reformulate_and_retry(self, query: str) -> list[RerankResult]:
        """Переформулировать запрос через LLM и повторить поиск + реранкинг."""
        prompt = REFORMULATE_USER_TEMPLATE.format(query=query)
        response = self._llm.generate(
            prompt=prompt,
            system_prompt=REFORMULATE_SYSTEM,
            temperature=0.3,
        )
        self._track_llm_call(response.prompt_tokens, response.completion_tokens)

        new_query = response.text.strip()
        logger.info("CRAG reformulate: '%s' -> '%s'", query, new_query)

        # Повторный поиск + реранкинг (без повторной оценки уверенности)
        return self._search_and_rerank(new_query)


# ── Утилиты ───────────────────────────────────────────────────────


def _parse_confidences(raw: str, total: int) -> list[Confidence]:
    """Распарсить пакетный ответ LLM с оценками уверенности.

    Ожидаемый формат: ``ВЫСОКАЯ, НИЗКАЯ, НЕОПРЕДЕЛЁННАЯ, ...``
    Для reasoning-моделей берём последнюю подходящую последовательность.

    Returns:
        Список Confidence длины total. Нераспознанные → UNCERTAIN.
    """
    text = raw.upper()

    # Извлекаем все вхождения ключевых слов в порядке появления
    pattern = re.compile(r"(ВЫСОКАЯ|HIGH|НИЗКАЯ|LOW|НЕОПРЕДЕЛ[ЁЕ]ННАЯ|UNCERTAIN)")
    matches = pattern.findall(text)

    # Если совпадений больше total — берём последние total (reasoning-модели
    # часто пишут анализ перед ответом)
    if len(matches) > total:
        matches = matches[-total:]

    result: list[Confidence] = []
    for m in matches:
        if m in ("ВЫСОКАЯ", "HIGH"):
            result.append(Confidence.HIGH)
        elif m in ("НИЗКАЯ", "LOW"):
            result.append(Confidence.LOW)
        else:
            result.append(Confidence.UNCERTAIN)

    # Дополняем до total, если распознали меньше
    while len(result) < total:
        result.append(Confidence.UNCERTAIN)

    return result[:total]


def _split_document(text: str) -> list[str]:
    """Декомпозировать документ корпуса на логические части.

    Структура документа::

        Наименование: ...
        Единица измерения: ...

        Предложения поставщиков:
        - Поставщик1: материал X руб., работа Y руб. (дата)
        - Поставщик2: материал X руб., работа Y руб. (дата)

    Каждая часть = заголовок (наименование + ед.изм.) + одно предложение.
    Если разбить не удалось -- возвращаем документ целиком.
    """
    lines = text.strip().split("\n")

    # Разделяем заголовок и предложения
    header_lines: list[str] = []
    offers: list[str] = []
    current_offer: list[str] = []

    in_offers = False
    for line in lines:
        stripped = line.strip()

        # Строка-предложение поставщика начинается с «- »
        if stripped.startswith("- ") and ":" in stripped:
            in_offers = True
            if current_offer:
                offers.append("\n".join(current_offer))
            current_offer = [line]
        elif in_offers and stripped:
            # Продолжение предыдущего предложения (перенос строки)
            current_offer.append(line)
        elif not in_offers:
            header_lines.append(line)
        # Пропускаем пустые строки внутри блока предложений

    if current_offer:
        offers.append("\n".join(current_offer))

    if len(offers) <= 1:
        # Один поставщик или нет предложений -- нечего разбивать
        return [text]

    # Каждая часть = заголовок + одно предложение
    header = "\n".join(header_lines).strip()
    parts: list[str] = []
    for offer in offers:
        parts.append(header + "\n\n" + offer.strip())

    return parts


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
