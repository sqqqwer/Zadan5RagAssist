import logging
from pathlib import Path

from app.llm.client import LLMClient
from app.logger.rag_metrics import RagMetrics, measure_stage
from app.search.store import Hit

logger = logging.getLogger(__name__)

ANSWER_PROMPT_PATH = Path("data/promts/answer.txt")
PROMPT_VERSION = "ask-v1"
NOT_FOUND_TOKEN = "NOT_FOUND"


def build_messages(question: str, hits: list[Hit]) -> list[dict[str, str]]:
    prompt = ANSWER_PROMPT_PATH.read_text(encoding="utf-8").rstrip("\n")
    docs = "\n\n".join(f"[{i}]{h.ref}:\n{h.quote}" for i, h in enumerate(hits, start=1))
    user = f"<документы>\n{docs}\n</документы>\n\nВопрос пользователя:{question}"
    return [{"role": "system", "content": prompt}, {"role": "user", "content": user}]


def generate_answer(
    question: str,
    hits: list[Hit],
    llm: LLMClient,
    max_tokens: int,
    *,
    metrics: RagMetrics | None = None,
) -> str | None:
    """Возвращает текст ответа, None — если LLM недоступна или сказала NOT_FOUND."""
    try:
        messages = build_messages(question, hits)
        if metrics is not None:
            metrics["llm_called"] = True
            metrics["llm_prompt_version"] = PROMPT_VERSION
            metrics["llm_message"] = next(
                (
                    message["content"]
                    for message in messages
                    if message["role"] == "user"
                ),
                None,
            )
        with measure_stage(metrics, "llm_ms"):
            raw, usage = llm.complete(messages, max_tokens=max_tokens)
        if metrics is not None:
            metrics["llm_usage"] = usage
    except Exception as exc:
        if metrics is not None:
            metrics["llm_error"] = type(exc).__name__
        logger.exception("llm_failed llm_prompt_version=%s", PROMPT_VERSION)
        return None
    if not raw:
        if metrics is not None:
            metrics["llm_error"] = "empty_response"
        return None
    if NOT_FOUND_TOKEN in raw:
        if metrics is not None:
            metrics["refusal_reason"] = "not_found"
        return None
    return raw
