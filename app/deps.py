from typing import Annotated

from fastapi import Depends, Request

from app.llm.client import LLMClient
from app.search.embedder import Embedder
from app.search.retriever import Retriever
from app.search.store import ChromaStore


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_store(request: Request) -> ChromaStore:
    return request.app.state.store


def get_retriever(request: Request) -> Retriever:
    return request.app.state.retriever


def get_llm(request: Request) -> LLMClient | None:
    return getattr(request.app.state, "llm", None)


def get_rewriter(request: Request) -> LLMClient | None:
    return getattr(request.app.state, "rewriter", None)


EmbedderDependency = Annotated[Embedder, Depends(get_embedder)]
StoreDependency = Annotated[ChromaStore, Depends(get_store)]
RetrieverDependency = Annotated[Retriever, Depends(get_retriever)]
LLMDependency = Annotated[LLMClient | None, Depends(get_llm)]
RewriterDependency = Annotated[LLMClient | None, Depends(get_rewriter)]
