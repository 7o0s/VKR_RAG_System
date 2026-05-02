"""LLM-based реранкинг результатов поиска через OpenRouter.

Все фрагменты отправляются в ОДНОМ запросе к LLM.
LLM возвращает ранжированный список номеров через запятую.
"""

import re
from dataclasses import dataclass

from app.core.logger import logger
from app.generation.llm_client import LLMClient
from app.generation.prompts import RERANK_BATCH_SYSTEM, RERANK_BATCH_USER_TEMPLATE


@dataclass
class RerankResult:
    """Результат после реранкинга."""

    doc_id: str
    text: str
    metadata: dict
    original_rank: int
    relevance_score: int  # 1-10, вычисляется из позиции в ранжировании


class Reranker:
    """LLM-based реранкинг: все фрагменты в одном запросе к LLM.

    Фрагменты нумеруются и отправляются одним промптом.
    LLM возвращает номера в порядке убывания релевантности.
    Если ответ не парсится — фрагменты возвращаются в исходном порядке.

    Args:
        llm_client: Экземпляр LLMClient. Если не передан — создаётся новый.
    """

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm = llm_client or LLMClient()

    def rerank(
        self,
        query: str,
        results: list,
        top_k: int | None = None,
    ) -> list[RerankResult]:
        """Переранжировать результаты поиска через LLM (1 вызов).

        Args:
            query: Исходный запрос пользователя.
            results: Список результатов (объекты с полями doc_id, text, metadata).
            top_k: Сколько лучших вернуть. По умолчанию — все.

        Returns:
            Список RerankResult, отсортированный по убыванию релевантности.
        """
        if not results:
            logger.info("Reranker: empty results list, nothing to rerank")
            return []

        total = len(results)
        logger.info("Reranker: ranking %d fragments (1 LLM call)", total)

        # Собираем пронумерованный список фрагментов
        fragments_text = self._build_fragments_text(results)

        # Один вызов LLM
        ranked_indices = self._call_llm(query, fragments_text, total)

        # Собираем результаты в порядке ранжирования
        ranked: list[RerankResult] = []
        for position, idx in enumerate(ranked_indices):
            r = results[idx]
            # Линейная шкала: первый=10, последний=1
            score = max(1, round(10 * (total - position) / total))
            ranked.append(RerankResult(
                doc_id=r.doc_id,
                text=r.text,
                metadata=r.metadata,
                original_rank=idx + 1,
                relevance_score=score,
            ))

        if top_k and len(ranked) > top_k:
            ranked = ranked[:top_k]

        logger.info(
            "Reranker: done, top=%s (score=%d), returned %d/%d",
            ranked[0].doc_id if ranked else "N/A",
            ranked[0].relevance_score if ranked else 0,
            len(ranked), total,
        )
        return ranked

    # -- Internal -------------------------------------------------------

    @staticmethod
    def _build_fragments_text(results: list) -> str:
        """Собрать пронумерованный список фрагментов для промпта."""
        parts: list[str] = []
        for i, r in enumerate(results, 1):
            # Обрезаем до ~300 символов, чтобы уложиться в контекст
            text = r.text if len(r.text) <= 300 else r.text[:300] + "..."
            parts.append(f"[{i}] {text}")
        return "\n\n".join(parts)

    def _call_llm(self, query: str, fragments_text: str, total: int) -> list[int]:
        """Вызвать LLM и распарсить ответ в список 0-based индексов.

        При ошибке парсинга возвращает исходный порядок [0, 1, 2, ...].
        """
        prompt = RERANK_BATCH_USER_TEMPLATE.format(
            query=query,
            fragments=fragments_text,
            count=total,
        )

        try:
            system = RERANK_BATCH_SYSTEM.format(count=total)
            response = self._llm.generate(
                prompt=prompt,
                system_prompt=system,
                temperature=0.0,
                # Reasoning-модели пишут анализ перед ответом —
                # даём достаточно токенов, чтобы дописать до числовой части.
                max_tokens=512,
            )
            raw = response.text.strip()
            logger.info("Reranker LLM raw (%d chars): '%.120s'", len(raw), raw)

            indices = self._parse_ranking(raw, total)
            return indices

        except Exception:
            logger.warning("Reranker: LLM error, returning original order")
            return list(range(total))

    @staticmethod
    def _parse_ranking(raw: str, total: int) -> list[int]:
        """Распарсить ответ LLM в список 0-based индексов.

        Стратегия:
        1. Ищем последовательность ``N, N, N, ...`` (числа через запятую)
           — это основной ожидаемый формат.
        2. Если не нашли — извлекаем все числа из текста по порядку.
        3. Принимаем результат если нашли >= 3 валидных индекса.
        4. Иначе — fallback к исходному порядку.
        """
        # Стратегия 1: найти цепочки чисел через запятую
        # Ищем паттерны вида "3, 1, 5, 2, 4" или "3,1,5,2,4"
        csv_matches = re.findall(
            r"\b(\d{1,2}(?:\s*,\s*\d{1,2})+)\b", raw,
        )

        if csv_matches:
            # Берём ПОСЛЕДНЮЮ подходящую — reasoning-модели пишут ответ в конце.
            # Из последних выбираем самую длинную (на случай нескольких в конце).
            best = max(csv_matches[-3:], key=len) if len(csv_matches) > 1 else csv_matches[-1]
            numbers = [int(x) for x in re.findall(r"\d+", best)]
            # Фильтруем: оставляем только числа в допустимом диапазоне [1..total]
            numbers = [n for n in numbers if 1 <= n <= total]
            logger.info("Reranker: found CSV sequence with %d valid numbers", len(numbers))
        else:
            # Стратегия 2: все числа из текста
            numbers = [int(x) for x in re.findall(r"\d+", raw)]

        if not numbers:
            logger.warning("Reranker: no numbers found, fallback")
            return list(range(total))

        # Конвертируем 1-based -> 0-based, фильтруем невалидные
        seen: set[int] = set()
        indices: list[int] = []
        for n in numbers:
            idx = n - 1
            if 0 <= idx < total and idx not in seen:
                seen.add(idx)
                indices.append(idx)

        if len(indices) < 3:
            logger.warning(
                "Reranker: parsed only %d/%d indices, fallback",
                len(indices), total,
            )
            return list(range(total))

        # Добавляем пропущенные номера в конец
        for i in range(total):
            if i not in seen:
                indices.append(i)

        logger.info("Reranker: parsed %d/%d indices successfully", len(seen), total)
        return indices
