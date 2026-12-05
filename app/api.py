import re
import time
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool

from app.config import get_settings
from app.deps import (
    LLMDependency,
    RetrieverDependency,
    RewriterDependency,
    StoreDependency,
)
from app.llm.rag import generate_answer
from app.logger.rag_metrics import RagMetrics
from app.schemas import (
    DISCLAIMER,
    NOT_FOUND_MESSAGE,
    AskRequest,
    AskResponse,
    Citation,
    SearchResponse,
)
from app.search.retriever import match_article_number
from app.search.store import ChromaStore, Hit


class RagLogData(RagMetrics):
    request_id: str | None
    question: str
    k: int
    hits: list[dict[str, str | float]]


def _prepare_rag_log_data(request: Request, payload: AskRequest) -> RagLogData:
    log_data: RagLogData = {
        "request_id": getattr(request.state, "request_id", None),
        "question": payload.question,
        "k": payload.top_k,
        "hits": [],
        "rewrite_ms": None,
        "embed_ms": None,
        "vector_search_ms": None,
        "bm25_search_ms": None,
        "rerank_ms": None,
        "search_ms": None,
        "llm_ms": None,
        "rewrite_called": False,
        "llm_called": False,
        "rewrite_prompt_version": None,
        "llm_prompt_version": None,
        "rewrite_message": None,
        "llm_message": None,
        "rewrite_usage": None,
        "llm_usage": None,
        "refusal_reason": None,
        "rewrite_error": None,
        "llm_error": None,
    }
    request.state.rag_log_data = log_data
    return log_data


def _record_retrieved_hits(log_data: RagLogData, hits: list[Hit]) -> None:
    log_data["hits"] = [{"id": hit.id, "score": hit.score} for hit in hits]


def _to_citations(hits) -> list[Citation]:
    return [
        Citation(
            ref=h.ref,
            article=h.article,
            part=h.part,
            quote=h.quote,
            score=round(h.score, 4),
        )
        for h in hits
    ]


def _expand_enumerations(hits: list[Hit], store: ChromaStore) -> list[Hit]:
    context: list[Hit] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.id in seen:
            continue

        chunks = [hit]
        if hit.kind == "enumeration" and hit.article is not None:
            chunks = (
                sorted(
                    (
                        chunk
                        for chunk in store.get_by_article(hit.article)
                        if chunk.part == hit.part
                    ),
                    key=lambda chunk: int(chunk.id.rsplit("-", 1)[-1]),
                )
                or chunks
            )

        for chunk in chunks:
            if chunk.id not in seen:
                context.append(chunk)
                seen.add(chunk.id)

    return context


router = APIRouter(prefix="/api/v1")


@router.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
def readyz(store: StoreDependency) -> dict[str, object]:
    count = store.count()
    if count == 0:
        raise HTTPException(503, detail="Индекс пуст: запусти scripts/ingest.py")
    return {
        "status": "ready",
        "documents": count,
        "collection": get_settings().chroma_collection_name,
    }


@router.get("/search")
async def search(
    request: Request,
    ask_request: Annotated[AskRequest, Query()],
    retriever: RetrieverDependency,
    rewriter: RewriterDependency,
) -> SearchResponse:
    started = time.perf_counter()
    log_data = _prepare_rag_log_data(request, ask_request)
    hits = await run_in_threadpool(
        retriever.retrieve,
        ask_request.question,
        ask_request.top_k,
        rewriter,
        metrics=log_data,
    )
    _record_retrieved_hits(log_data, hits)
    return SearchResponse(
        query=ask_request.question,
        took_ms=int((time.perf_counter() - started) * 1000),
        collection=get_settings().chroma_collection_name,
        results=_to_citations(hits),
    )


@router.get("/articles/{number}")
async def article(
    number: str,
    store: StoreDependency,
) -> list[Citation]:
    if not re.fullmatch(r"\d+(\.\d+)?", number):
        raise HTTPException(422, detail="Некорректный номер статьи")
    hits = store.get_by_article(number)
    if not hits:
        raise HTTPException(404, detail=f"Статья {number} не найдена")
    return _to_citations(hits)


@router.post("/ask")
async def ask(
    request: Request,
    payload: AskRequest,
    store: StoreDependency,
    retriever: RetrieverDependency,
    rewriter: RewriterDependency,
    llm: LLMDependency,
) -> AskResponse:
    started = time.perf_counter()
    log_data = _prepare_rag_log_data(request, payload)
    settings = get_settings()
    hits = await run_in_threadpool(
        retriever.retrieve,
        payload.question,
        payload.top_k,
        rewriter,
        use_article_lookup=True,
        metrics=log_data,
    )
    _record_retrieved_hits(log_data, hits)

    if not hits:
        if log_data["refusal_reason"] is None:
            log_data["refusal_reason"] = "no_hits"
        return AskResponse(
            found=False,
            answer=f"{NOT_FOUND_MESSAGE}\n\n{DISCLAIMER}",
            citations=[],
            llm_used=False,
            took_ms=int((time.perf_counter() - started) * 1000),
        )

    answer: str | None = None

    if llm is not None and match_article_number(payload.question) is None:
        context = await run_in_threadpool(_expand_enumerations, hits, store)
        answer = await run_in_threadpool(
            generate_answer,
            payload.question,
            context,
            llm,
            settings.llm_max_tokens,
            metrics=log_data,
        )

    return AskResponse(
        found=True,  # цитаты нашлись; answer может отсутствовать
        answer=f"{answer}\n\n{DISCLAIMER}" if answer is not None else None,
        citations=_to_citations(hits),  # ЦИТАТЫ ВСЕГДА ИЗ БД
        llm_used=answer is not None,
        took_ms=int((time.perf_counter() - started) * 1000),
    )
