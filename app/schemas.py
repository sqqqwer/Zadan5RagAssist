import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.config import get_settings

NOT_FOUND_MESSAGE = "В тексте Конституции РФ прямого ответа на этот вопрос не нашлось."
DISCLAIMER = (
    "Сервис возвращает выдержки из текста и **не является юридической консультацией**. "
    f"Ревизия цитируемой конституции: {get_settings().revision}"
)
QUESTION_ROLE_PREFIX = re.compile(
    r"^[ \t]*(?:(?:system|assistant)[ \t]*:[ \t]*)+",
    re.IGNORECASE | re.MULTILINE,
)


class Citation(BaseModel):
    ref: str
    article: str | None = None
    part: int | None = None
    quote: str
    score: float


class SearchResponse(BaseModel):
    query: str
    took_ms: int
    collection: str
    results: list[Citation]


class AskRequest(BaseModel):
    question: str = Field(
        alias="q", min_length=1, max_length=get_settings().max_question_length
    )
    top_k: int = Field(alias="k", default=get_settings().default_k, ge=1, le=10)

    @field_validator("question", mode="before")
    @classmethod
    def sanitize_question(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        question = QUESTION_ROLE_PREFIX.sub("", value).strip()
        return question[: get_settings().max_question_length].rstrip()


class AskResponse(BaseModel):
    found: bool
    answer: str | None
    citations: list[Citation]
    llm_used: bool
    took_ms: int
    disclaimer: str = DISCLAIMER
