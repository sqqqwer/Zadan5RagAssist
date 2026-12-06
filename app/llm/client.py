from threading import BoundedSemaphore
from typing import Protocol, TypedDict, cast

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam


class TokenUsage(TypedDict):
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


class LLMClient(Protocol):
    def complete(
        self, messages: list[dict], max_tokens: int
    ) -> tuple[str, TokenUsage | None]: ...


class OpenAICompatibleClient:
    """Работает с любым OpenAI-совместимым endpoint: облако или локальный сервер."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None,
        timeout: float,
        *,
        max_concurrency: int = 1,
    ) -> None:
        self._client = OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=2
        )
        self._model = model
        self._semaphore = BoundedSemaphore(max_concurrency)

    def complete(
        self, messages: list[dict], max_tokens: int
    ) -> tuple[str, TokenUsage | None]:
        if not self._semaphore.acquire(timeout=1.0):
            raise TimeoutError(f"Модель {self._model} занята")
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=cast(list[ChatCompletionMessageParam], messages),
                temperature=0.0,
                max_tokens=max_tokens,
            )
        finally:
            self._semaphore.release()
        text = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        if usage is None:
            return text, None
        return text, TokenUsage(
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
        )


class EchoLLM:
    """Fake для тестов и работы без ключа."""

    def __init__(
        self, canned: str = "Ответ по фрагментам. [Статья 3, часть 1]"
    ) -> None:
        self.canned = canned
        self.calls: list[list[dict]] = []

    def complete(
        self, messages: list[dict], max_tokens: int
    ) -> tuple[str, TokenUsage | None]:
        self.calls.append(messages)
        return self.canned, None
