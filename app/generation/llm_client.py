"""Клиент OpenRouter API через OpenAI SDK."""

import time
from dataclasses import dataclass

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from app.core.config import (
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
)
from app.core.exceptions import (
    ConfigError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.core.logger import logger


@dataclass
class LLMResponse:
    """Результат вызова LLM."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    elapsed_seconds: float


class LLMClient:
    """Клиент для генерации текста через OpenRouter API.

    Args:
        api_key: Ключ OpenRouter. Если не указан -- берётся из конфига.
        model: Идентификатор модели. По умолчанию из конфига.
        temperature: Температура генерации.
        max_tokens: Максимум токенов в ответе.
        max_retries: Количество повторных попыток при rate-limit / сетевых ошибках.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_retries: int = 5,
    ) -> None:
        self.model = model or LLM_MODEL
        self.temperature = temperature if temperature is not None else LLM_TEMPERATURE
        self.max_tokens = max_tokens or LLM_MAX_TOKENS
        self.max_retries = max_retries

        resolved_key = api_key or OPENROUTER_API_KEY
        if not resolved_key:
            raise ConfigError(
                "API-ключ OpenRouter не задан. "
                "Создайте файл .env в корне проекта и укажите OPENROUTER_API_KEY.",
            )

        self._client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=resolved_key,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Отправить запрос к LLM и получить ответ.

        Args:
            prompt: Пользовательский запрос.
            system_prompt: Системное сообщение (опционально).
            temperature: Переопределить температуру для этого вызова.
            max_tokens: Переопределить max_tokens для этого вызова.

        Returns:
            LLMResponse с текстом ответа и метриками.

        Raises:
            LLMRateLimitError: Если исчерпан лимит запросов.
            LLMTimeoutError: Если сеть недоступна или таймаут.
            LLMError: Если все попытки исчерпаны по иной причине.
        """
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens or self.max_tokens

        last_error: Exception | None = None
        last_was_rate_limit = False

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.info(
                    "LLM запрос [attempt %d/%d] model=%s temp=%.1f max_tokens=%d",
                    attempt,
                    self.max_retries,
                    self.model,
                    temp,
                    tokens,
                )

                start = time.perf_counter()
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temp,
                    max_tokens=tokens,
                )
                elapsed = time.perf_counter() - start

                usage = response.usage
                prompt_tok = usage.prompt_tokens if usage else 0
                completion_tok = usage.completion_tokens if usage else 0
                total_tok = usage.total_tokens if usage else 0

                text = response.choices[0].message.content or ""

                logger.info(
                    "LLM ответ: %d prompt + %d completion = %d tokens, %.2fs",
                    prompt_tok,
                    completion_tok,
                    total_tok,
                    elapsed,
                )

                return LLMResponse(
                    text=text,
                    model=self.model,
                    prompt_tokens=prompt_tok,
                    completion_tokens=completion_tok,
                    total_tokens=total_tok,
                    elapsed_seconds=round(elapsed, 3),
                )

            except RateLimitError as e:
                last_error = e
                last_was_rate_limit = True
                wait = 10 * attempt  # 10, 20, 30, 40, 50s for free tier
                logger.warning(
                    "Rate limit (attempt %d/%d). Waiting %ds...",
                    attempt,
                    self.max_retries,
                    wait,
                )
                time.sleep(wait)

            except (APIConnectionError, APITimeoutError) as e:
                last_error = e
                last_was_rate_limit = False
                wait = 2 ** attempt
                logger.warning(
                    "Network error: %s (attempt %d/%d). Waiting %ds...",
                    type(e).__name__,
                    attempt,
                    self.max_retries,
                    wait,
                )
                time.sleep(wait)

            except APIStatusError as e:
                last_error = e
                last_was_rate_limit = False
                logger.error("LLM API error: %s (status %d)", e.message, e.status_code)
                break  # non-retryable API error

        # Raise the appropriate custom exception
        detail = str(last_error) if last_error else ""

        if last_was_rate_limit:
            raise LLMRateLimitError(
                "Превышен лимит запросов к LLM. Бесплатная модель "
                "ограничена 50 запросами в день. Попробуйте позже "
                "или добавьте кредиты на openrouter.ai.",
                detail=detail,
            )

        if isinstance(last_error, (APIConnectionError, APITimeoutError)):
            raise LLMTimeoutError(
                "Не удалось связаться с сервером LLM (OpenRouter). "
                "Проверьте подключение к интернету и попробуйте снова.",
                detail=detail,
            )

        raise LLMError(
            "Ошибка генерации ответа LLM. Попробуйте повторить запрос.",
            detail=detail,
        )
