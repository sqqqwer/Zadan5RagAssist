import sys
from hashlib import sha256
from types import ModuleType
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.llm.client import EchoLLM
from app.search.store import Hit

QUESTION = "Кто источник власти в РФ?"
HIT = Hit(
    id="art-3-p-1",
    quote="Носителем суверенитета и единственным источником власти в Российской Федерации является ее многонациональный народ.",
    ref="Статья 3, часть 1",
    article="3",
    part=1,
    score=1.0,
)
CITATION = {
    "ref": HIT.ref,
    "article": HIT.article,
    "part": HIT.part,
    "quote": HIT.quote,
    "score": HIT.score,
}


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [value / 255 for value in sha256(text.encode("utf-8")).digest()]


class FakeStore:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def search(self, vector: list[float], k: int) -> list[Hit]:
        return [HIT][:k] if vector == self.vector else []

    def get_by_article(self, article: str) -> list[Hit]:
        return [HIT] if article == HIT.article else []


class FakeReranker:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [1.0] * len(pairs)


@pytest.fixture(scope="module")
def api_dependencies():
    transformers = ModuleType("sentence_transformers")
    transformers.CrossEncoder = FakeReranker
    transformers.SentenceTransformer = FakeEmbedder
    with patch.dict(sys.modules, {"sentence_transformers": transformers}):
        from app.api import router
        from app.deps import get_llm, get_retriever, get_store
        from app.search.retriever import Retriever

    return router, get_llm, get_retriever, get_store, Retriever


@pytest.fixture
def api_client(api_dependencies):
    router, get_llm, get_retriever, get_store, Retriever = api_dependencies
    embedder = FakeEmbedder()
    store = FakeStore(embedder.embed_query(QUESTION))
    retriever = Retriever(
        embedder, store, FakeReranker(), Settings(_env_file=None, use_hybrid=False)
    )
    llm = EchoLLM()
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_llm] = lambda: llm

    with TestClient(app) as client:
        yield client, llm


def test_search(api_client):
    client, _ = api_client
    response = client.get("/api/v1/search", params={"q": QUESTION, "k": 1})

    assert response.status_code == 200
    data = response.json()
    took_ms = data.pop("took_ms")
    assert isinstance(took_ms, int)
    assert took_ms >= 0
    assert data == {
        "query": QUESTION,
        "collection": get_settings().chroma_collection_name,
        "results": [CITATION],
    }


def test_search_short_query(api_client):
    client, _ = api_client
    response = client.get("/api/v1/search", params={"q": ""})

    assert response.status_code == 422


def test_article_not_found(api_client):
    client, _ = api_client
    response = client.get("/api/v1/articles/999")

    assert response.status_code == 404


def test_ask_without_hits(api_client):
    client, llm = api_client
    response = client.post("/api/v1/ask", json={"q": "Какая погода в Москве?", "k": 1})

    assert response.status_code == 200
    data = response.json()
    assert data["found"] is False
    assert data["citations"] == []
    assert data["llm_used"] is False
    assert llm.calls == []


def test_ask_with_failed_llm(api_client):
    client, llm = api_client
    with patch.object(llm, "complete", side_effect=TimeoutError) as complete:
        response = client.post("/api/v1/ask", json={"q": QUESTION, "k": 1})

    complete.assert_called_once()
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is True
    assert data["answer"] is None
    assert data["citations"] == [CITATION]
    assert data["llm_used"] is False
