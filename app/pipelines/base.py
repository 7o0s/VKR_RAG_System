"""Абстрактный базовый класс для RAG-пайплайнов."""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime

from app.core.config import LOGS_DIR
from app.core.exceptions import PipelineError, VKRError
from app.core.logger import logger


@dataclass
class PipelineResult:
    """Результат работы RAG-пайплайна.

    Attributes:
        answer: Текст ответа LLM.
        sources: Использованные фрагменты корпуса (doc_id, text, score).
        metadata: Метрики выполнения (время, токены, API-вызовы).
    """

    answer: str
    sources: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    generation_prompt: str = ""
    generation_system: str = ""


class RAGPipeline(ABC):
    """Абстрактный базовый класс для всех RAG-пайплайнов.

    Определяет единый интерфейс ``process(query)`` и трекинг метрик.
    Все три архитектуры (Naive, HyDE, CRAG) наследуют этот класс.
    """

    name: str = "base"

    def __init__(self) -> None:
        self._api_calls: int = 0
        self._total_tokens: int = 0
        self._prompt_tokens: int = 0
        self._completion_tokens: int = 0

    def _reset_metrics(self) -> None:
        """Сбросить счётчики перед новым запросом."""
        self._api_calls = 0
        self._total_tokens = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0

    def _track_llm_call(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Учесть один вызов LLM в метриках."""
        self._api_calls += 1
        self._prompt_tokens += prompt_tokens
        self._completion_tokens += completion_tokens
        self._total_tokens += prompt_tokens + completion_tokens

    def _build_metadata(self, elapsed: float) -> dict:
        """Собрать метаданные выполнения."""
        return {
            "pipeline": self.name,
            "elapsed_seconds": round(elapsed, 3),
            "api_calls": self._api_calls,
            "prompt_tokens": self._prompt_tokens,
            "completion_tokens": self._completion_tokens,
            "total_tokens": self._total_tokens,
        }

    @staticmethod
    def _build_source(doc_id: str, text: str, score: float) -> dict:
        """Сформировать запись об использованном источнике."""
        return {"doc_id": doc_id, "text": text, "score": round(score, 4)}

    def process(self, query: str, output_format: str = "text") -> PipelineResult:
        """Обработать запрос пользователя через RAG-пайплайн.

        Обёртка над ``_run``: валидация, сброс метрик, замер времени,
        сбор metadata, перехват ошибок.

        Args:
            query: Текстовый запрос пользователя.
            output_format: Формат вывода (``"text"`` / ``"table"`` / ``"estimate"``).

        Returns:
            PipelineResult с ответом, источниками и метриками.

        Raises:
            PipelineError: При пустом запросе или непредвиденной ошибке.
            VKRError: Перебрасываются без изменения (LLMError и т.д.).
        """
        if not query or not query.strip():
            raise PipelineError("Введите поисковый запрос.")

        self._reset_metrics()
        start = time.perf_counter()

        try:
            result = self._run(query, output_format=output_format)
        except VKRError:
            raise  # already a domain error -- propagate as-is
        except Exception as exc:
            logger.exception("Unexpected error in pipeline '%s'", self.name)
            raise PipelineError(
                "Непредвиденная ошибка при обработке запроса. "
                "Попробуйте повторить или выберите другую архитектуру.",
                detail=str(exc),
            ) from exc

        elapsed = time.perf_counter() - start
        result.metadata = self._build_metadata(elapsed)

        self._log_query(query, result)

        return result

    # ── Логирование запросов ─────────────────────────────────────

    _PIPELINE_LABELS: dict[str, str] = {
        "naive_rag": "Naive RAG",
        "hyde_rag": "HyDE Advanced RAG",
        "crag": "CRAG (Corrective)",
    }

    _QUERY_LOG = LOGS_DIR / "queries.log"

    def _log_query(self, query: str, result: "PipelineResult") -> None:
        """Записать запрос и ответ в logs/queries.log."""
        try:
            self._QUERY_LOG.parent.mkdir(parents=True, exist_ok=True)

            label = self._PIPELINE_LABELS.get(self.name, self.name)
            meta = result.metadata
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            sep = "=" * 80

            lines: list[str] = [sep]
            lines.append(f"[{ts}] Архитектура: {label}")
            lines.append(f"Запрос: {query}")

            # Фрагменты
            sources = result.sources
            lines.append(f"Найденные фрагменты ({len(sources)}):")
            for i, src in enumerate(sources, 1):
                text = src["text"][:100].replace("\n", " ")
                lines.append(f"  {i}. [{src['doc_id']}] {text}...")

            # Промпт генерации
            if result.generation_prompt:
                lines.append("Промпт для LLM:")
                if result.generation_system:
                    lines.append(f"[system] {result.generation_system}")
                lines.append(f"[user] {result.generation_prompt}")

            # Ответ
            lines.append("Ответ LLM:")
            lines.append(result.answer)

            # Метаданные
            lines.append(
                f"Метаданные: "
                f"API-вызовов: {meta.get('api_calls', 0)}, "
                f"токенов: {meta.get('total_tokens', 0)}, "
                f"время: {meta.get('elapsed_seconds', 0):.2f}с"
            )
            lines.append(sep)

            with open(self._QUERY_LOG, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

        except Exception:
            logger.warning("Failed to write query log", exc_info=True)

    @abstractmethod
    def _run(self, query: str, *, output_format: str = "text") -> PipelineResult:
        """Внутренняя логика пайплайна. Реализуется наследниками.

        Внутри вызывать ``self._track_llm_call(prompt_tok, completion_tok)``
        после каждого обращения к LLM.

        Args:
            query: Текстовый запрос пользователя.
            output_format: Формат вывода (``"text"`` / ``"table"`` / ``"estimate"``).

        Returns:
            PipelineResult с заполнёнными answer и sources.
            Поле metadata заполняется автоматически в ``process()``.
        """
