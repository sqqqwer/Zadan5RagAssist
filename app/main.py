from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sentence_transformers import CrossEncoder

from app.api import router
from app.config import get_settings
from app.llm.client import OpenAICompatibleClient
from app.logger.config import setup_logging
from app.middleware import (
    RateLimitMiddleware,
    assign_request_id_and_log_request,
    internal_server_error,
)
from app.search.embedder import Embedder
from app.search.retriever import Retriever
from app.search.store import ChromaStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    setup_logging()
    settings = get_settings()

    app.state.embedder = Embedder(settings.embedding_model, settings.embedding_device)
    app.state.store = ChromaStore(settings.chroma_path, settings.chroma_collection_name)
    app.state.retriever = Retriever(
        app.state.embedder,
        app.state.store,
        CrossEncoder(settings.reranker_model, device=settings.reranker_model_device),
        settings,
    )
    app.state.llm = (
        OpenAICompatibleClient(
            settings.llm_model,
            settings.llm_api_key.get_secret_value(),
            settings.llm_base_url,
            settings.llm_timeout,
            max_concurrency=settings.llm_max_concurrency,
        )
        if settings.llm_enabled and settings.llm_api_key
        else None
    )
    app.state.rewriter = (
        OpenAICompatibleClient(
            settings.rewrite_model,
            "local",
            settings.rewrite_base_url,
            settings.rewrite_timeout,
            max_concurrency=settings.rewrite_max_concurrency,
        )
        if settings.rewrite_enabled
        else None
    )
    yield
    app.state.retriever = app.state.store = app.state.embedder = app.state.llm = None
    app.state.rewriter = None


app = FastAPI(
    title="Constitution RAG",
    lifespan=lifespan,
)

app.add_middleware(RateLimitMiddleware, limit=get_settings().rate_limit_per_minute)
app.middleware("http")(assign_request_id_and_log_request)
app.add_exception_handler(500, internal_server_error)
app.include_router(router)
