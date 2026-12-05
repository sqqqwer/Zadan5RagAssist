from collections.abc import Generator
from contextlib import contextmanager
from time import perf_counter
from typing import Literal, TypedDict

from app.llm.client import TokenUsage

RagStage = Literal[
    "rewrite_ms",
    "embed_ms",
    "vector_search_ms",
    "bm25_search_ms",
    "rerank_ms",
    "search_ms",
    "llm_ms",
]


class RagMetrics(TypedDict):
    rewrite_ms: float | None
    embed_ms: float | None
    vector_search_ms: float | None
    bm25_search_ms: float | None
    rerank_ms: float | None
    search_ms: float | None
    llm_ms: float | None
    rewrite_called: bool
    llm_called: bool
    rewrite_prompt_version: str | None
    llm_prompt_version: str | None
    rewrite_message: str | None
    llm_message: str | None
    rewrite_usage: TokenUsage | None
    llm_usage: TokenUsage | None
    refusal_reason: Literal["out_of_scope", "not_found", "no_hits"] | None
    rewrite_error: str | None
    llm_error: str | None


@contextmanager
def measure_stage(
    metrics: RagMetrics | None, stage: RagStage
) -> Generator[None, None, None]:
    if metrics is None:
        yield
        return

    started = perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (perf_counter() - started) * 1000
        metrics[stage] = (metrics[stage] or 0) + elapsed_ms
        if stage in ("vector_search_ms", "bm25_search_ms", "rerank_ms"):
            metrics["search_ms"] = (metrics["search_ms"] or 0) + elapsed_ms
