from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import chromadb
from chromadb.api.types import Metadatas, PyEmbeddings, Where

from app.ingest.chunker import Chunk


@dataclass(frozen=True)
class Hit:
    id: str
    quote: str
    ref: str
    article: str | None
    part: int | None
    score: float  # косинусная близость в [-1, 1]; чем больше, тем релевантнее
    kind: str | None = None


def _clean(meta: dict[str, Any]) -> dict[str, Any]:
    # Chroma принимает только скаляры и не принимает None
    return {k: v for k, v in meta.items() if v is not None}


class ChromaStore:
    def __init__(self, path: Path | None, collection_name: str) -> None:
        self._client = (
            chromadb.EphemeralClient()
            if path is None
            else chromadb.PersistentClient(path=str(path))
        )
        # ВАЖНО: метрика фиксируется при создании коллекции и потом не меняется.
        # В разных версиях chromadb параметр задаётся по-разному — сверься с докой своей версии.
        self._collection = self._client.get_or_create_collection(
            name=collection_name, configuration={"hnsw": {"space": "cosine"}}
        )

    def recreate(self, collection_name: str) -> None:
        self._client.delete_collection(collection_name)
        self._collection = self._client.get_or_create_collection(
            name=collection_name, configuration={"hnsw": {"space": "cosine"}}
        )

    def count(self) -> int:
        return self._collection.count()

    def upsert(
        self, chunks: list[Chunk], vectors: list[list[float]], batch: int = 512
    ) -> None:
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            batch_vectors: PyEmbeddings = list(vectors[start : start + batch])
            self._collection.upsert(
                ids=[c.id for c in part],
                embeddings=batch_vectors,
                documents=[c.quote for c in part],
                metadatas=[
                    _clean(
                        {
                            "ref": c.ref,
                            "article": c.article,
                            "part": c.part,
                            "chapter": c.chapter,
                            "chapter_title": c.chapter_title,
                            "kind": c.kind,
                        }
                    )
                    for c in part
                ],
            )

    def search(
        self, vector: list[float], k: int, where: Where | None = None
    ) -> list[Hit]:
        query_vectors: PyEmbeddings = [vector]
        res = self._collection.query(
            query_embeddings=query_vectors,
            n_results=k,
            where=where or None,
            include=["documents", "metadatas", "distances"],
        )

        hits: list[Hit] = []
        for cid, doc, meta, dist in zip(
            res["ids"][0],
            cast(list[list[str]], res["documents"])[0],
            cast(list[Metadatas], res["metadatas"])[0],
            cast(list[list[float]], res["distances"])[0],
        ):
            hits.append(
                Hit(
                    id=cid,
                    quote=doc,
                    ref=cast(str, meta.get("ref", "")),
                    article=cast(str | None, meta.get("article")),
                    part=cast(int | None, meta.get("part")),
                    score=1.0 - float(dist),  # cosine distance → cosine similarity
                    kind=cast(str | None, meta.get("kind")),
                )
            )

        return hits

    def get_by_ids(self, ids: list[str]) -> dict[str, Hit]:
        if not ids:
            return {}

        res = self._collection.get(ids=ids, include=["documents", "metadatas"])
        documents = cast(list[str], res["documents"])
        metadatas = cast(Metadatas, res["metadatas"])

        return {
            cid: Hit(
                id=cid,
                quote=doc,
                ref=cast(str, meta.get("ref", "")),
                article=cast(str | None, meta.get("article")),
                part=cast(int | None, meta.get("part")),
                score=0.0,
                kind=cast(str | None, meta.get("kind")),
            )
            for cid, doc, meta in zip(res["ids"], documents, metadatas)
        }

    def get_by_article(self, article: str) -> list[Hit]:
        res = self._collection.get(
            where={"article": article}, include=["documents", "metadatas"]
        )
        documents = cast(list[str], res["documents"])
        metadatas = cast(Metadatas, res["metadatas"])
        hits = [
            Hit(
                id=cid,
                quote=doc,
                ref=cast(str, meta.get("ref", "")),
                article=cast(str | None, meta.get("article")),
                part=cast(int | None, meta.get("part")),
                score=1.0,
                kind=cast(str | None, meta.get("kind")),
            )
            for cid, doc, meta in zip(res["ids"], documents, metadatas)
        ]
        return sorted(hits, key=lambda h: (h.part or 0, h.id))

    def all_chunks(self) -> list[Hit]:
        res = self._collection.get(include=["documents", "metadatas"])
        documents = cast(list[str], res["documents"])
        metadatas = cast(Metadatas, res["metadatas"])
        return [
            Hit(
                id=cid,
                quote=doc,
                ref=cast(str, meta.get("ref", "")),
                article=cast(str | None, meta.get("article")),
                part=cast(int | None, meta.get("part")),
                score=0.0,
                kind=cast(str | None, meta.get("kind")),
            )
            for cid, doc, meta in zip(res["ids"], documents, metadatas)
        ]
