import json
import logging
import re
from pathlib import Path

from sentence_transformers import CrossEncoder

from app.llm.client import LLMClient
from app.logger.rag_metrics import RagMetrics, measure_stage
from app.search.embedder import Embedder
from app.search.lexical import BM25Index
from app.search.store import ChromaStore, Hit

logger = logging.getLogger(__name__)
REWRITE_PROMPT_PATH = Path("data/promts/query_rewrite.txt")
REWRITE_PROMPT_VERSION = "rewrite-v1"
RE_ARTICLE_QUERY = re.compile(
    r"(?:(?:покажи|дай|открой|приведи)\s+|что\s+говорит\s+)?"
    r"(?:(?:стать[яю]|ст\.?)\s+)?(\d+(?:\.\d+)?)(?:-(?:я|ю|ая|ую|тая|тую))?"
    r"(?:\s+(?:статья|ст\.?))?"
    r"(?:\s+Конституции(?:\s+(?:РФ|Российской\s+Федерации))?)?\s*[.!?]?",
    re.IGNORECASE,
)


def match_article_number(query: str) -> str | None:
    match = RE_ARTICLE_QUERY.fullmatch(query.strip())
    return match.group(1) if match is not None else None


def rrf(
    rankings: list[list[str]], k: int = 60, *, weights: list[float] | None = None
) -> list[str]:
    """Reciprocal Rank Fusion: складываем обратные ранги с весом каждого списка."""
    if weights is None:
        weights = [1.0] * len(rankings)

    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda kv: -kv[1])]


class Retriever:
    def __init__(
        self, embedder: Embedder, store: ChromaStore, reranker: CrossEncoder, settings
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._settings = settings

        self._bm25: BM25Index | None = None
        if settings.use_hybrid:
            chunks = store.all_chunks()
            if chunks:
                self._bm25 = BM25Index(
                    [c.id for c in chunks], [c.quote for c in chunks]
                )

    def _rewrite_queries(
        self,
        query: str,
        rewriter: LLMClient,
        metrics: RagMetrics | None,
    ) -> list[str] | None:
        try:
            prompt = REWRITE_PROMPT_PATH.read_text(encoding="utf-8")
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": query},
            ]
            if metrics is not None:
                metrics["rewrite_called"] = True
                metrics["rewrite_prompt_version"] = REWRITE_PROMPT_VERSION
                metrics["rewrite_message"] = query
            with measure_stage(metrics, "rewrite_ms"):
                raw, usage = rewriter.complete(
                    messages, max_tokens=self._settings.rewrite_max_tokens
                )
            if metrics is not None:
                metrics["rewrite_usage"] = usage
            data = json.loads(raw)
        except Exception as exc:
            if metrics is not None:
                metrics["rewrite_error"] = type(exc).__name__
            logger.exception("rewrite_failed prompt_version=%s", REWRITE_PROMPT_VERSION)
            return []

        if isinstance(data, dict) and data.get("status") == "out_of_scope":
            if metrics is not None:
                metrics["refusal_reason"] = "out_of_scope"
            return None

        variants = data.get("queries") if isinstance(data, dict) else None
        if not isinstance(variants, list):
            if metrics is not None:
                metrics["rewrite_error"] = "invalid_response"
            return []

        seen = {query.strip().casefold()}
        rewrites: list[str] = []
        for variant in variants[:3]:
            if not isinstance(variant, str):
                continue
            variant = variant.strip()
            key = variant.casefold()
            if not variant or key in seen:
                continue
            seen.add(key)
            rewrites.append(variant)
        return rewrites

    def _find_candidates(
        self,
        query: str,
        metrics: RagMetrics | None,
    ) -> tuple[list[Hit], list[str]]:
        with measure_stage(metrics, "embed_ms"):
            vector = self._embedder.embed_query(query)
        with measure_stage(metrics, "vector_search_ms"):
            candidates = self._store.search(vector, self._settings.candidate_k)
        vector_ids = [hit.id for hit in candidates]

        if candidates and self._bm25 is not None:
            with measure_stage(metrics, "bm25_search_ms"):
                lexical_ids = self._bm25.search(query, self._settings.candidate_k)
            return candidates, rrf([vector_ids, lexical_ids])

        return candidates, vector_ids

    def retrieve(
        self,
        query: str,
        k: int,
        rewriter: LLMClient | None = None,
        *,
        use_article_lookup: bool = False,
        metrics: RagMetrics | None = None,
    ) -> list[Hit]:
        if use_article_lookup:
            article = match_article_number(query)
            if article is not None:
                with measure_stage(metrics, "search_ms"):
                    hits = self._store.get_by_article(article)
                return hits[:k]

        queries = [query]
        if rewriter is not None:
            rewrites = self._rewrite_queries(query, rewriter, metrics)
            if rewrites is None:
                return []
            queries.extend(rewrites)

        rankings: list[list[str]] = []
        by_id: dict[str, Hit] = {}
        for variant in queries:
            candidates, ranking = self._find_candidates(variant, metrics)
            rankings.append(ranking)
            for hit in candidates:
                previous = by_id.get(hit.id)
                if previous is None or hit.score > previous.score:
                    by_id[hit.id] = hit

        if not by_id or max(h.score for h in by_id.values()) < self._settings.min_score:
            return []

        order = rrf(rankings) if len(rankings) > 1 else rankings[0]
        # Чанки, найденные только через BM25, подтягиваем из хранилища.
        missing = [i for i in order if i not in by_id]
        if missing:
            with measure_stage(metrics, "search_ms"):
                by_id.update(self._store.get_by_ids(missing))
        ordered = [by_id[i] for i in order if i in by_id]

        rerank_candidates = ordered[: self._settings.candidate_k]
        pairs = [(query, f"{hit.ref}: {hit.quote}") for hit in rerank_candidates]
        with measure_stage(metrics, "rerank_ms"):
            scores = self._reranker.predict(pairs)
        ordered = [
            hit
            for _, hit in sorted(
                zip(scores, rerank_candidates), key=lambda pair: -pair[0]
            )
        ]

        seen: set[str] = set()
        result: list[Hit] = []
        for hit in ordered:
            if hit.id in seen:
                continue
            seen.add(hit.id)
            result.append(hit)
            if len(result) == k:
                break
        return result
