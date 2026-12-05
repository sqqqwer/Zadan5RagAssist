import argparse
import csv
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from chromadb.api.types import Where
from sentence_transformers import CrossEncoder

from app.config import Settings
from app.ingest.chunker import build_chunks
from app.ingest.loader import load_text
from app.ingest.parser import parse
from app.llm.client import OpenAICompatibleClient, TokenUsage
from app.logger.config import setup_logging
from app.search.embedder import Embedder
from app.search.retriever import REWRITE_PROMPT_PATH, Retriever
from app.search.store import ChromaStore, Hit

RECALL_AT = (1, 3, 5)


@dataclass(frozen=True)
class Variant:
    model: str
    hybrid: bool = True
    rewrite: bool = True
    heading: bool = True
    max_chars: int = 900
    use_article_lookup: bool = False
    current: bool = False

    @property
    def label(self) -> str:
        search = "Вектор"
        if self.hybrid:
            search += " + BM25"
        if self.rewrite:
            search += " + Qwen"
        heading = "с заголовками" if self.heading else "без заголовков"
        lookup = "с регуляркой" if self.use_article_lookup else "без регулярки"
        suffix = " (актуальная версия)" if self.current else ""
        return f"{search}, {Path(self.model).name}, {self.max_chars} символов, {heading}, {lookup}{suffix}"


class EvaluationStore(ChromaStore):
    best_score: float | None = None

    def search(self, vector: list[float], k: int, where: Where | None = None) -> list[Hit]:
        hits = super().search(vector, k, where)
        if hits:
            best = max(hit.score for hit in hits)
            self.best_score = best if self.best_score is None else max(self.best_score, best)
        return hits


class PreparedRewriter:
    def __init__(
        self, questions: list[tuple[str, set[str]]], url: str, model: str, max_tokens: int,
    ) -> None:
        client = OpenAICompatibleClient(model, "local", url, 120)
        prompt = REWRITE_PROMPT_PATH.read_text(encoding="utf-8")
        self.responses: dict[str, tuple[str, TokenUsage | None]] = {}
        for question, _ in questions:
            if question in self.responses:
                continue
            messages = [{"role": "system", "content": prompt}, {"role": "user", "content": question}]
            self.responses[question] = client.complete(messages, max_tokens)
            if len(self.responses) % 5 == 0:
                print(f"Qwen: готово {len(self.responses)} ответов", file=sys.stderr, flush=True)

    def complete(self, messages: list[dict], max_tokens: int) -> tuple[str, TokenUsage | None]:
        return self.responses[messages[-1]["content"]]


def _read_questions(path: Path) -> list[tuple[str, set[str]]]:
    questions: list[tuple[str, set[str]]] = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"question", "expected_articles"}.issubset(rows.fieldnames or []):
            raise ValueError("В CSV нужны столбцы question и expected_articles")
        for line, row in enumerate(rows, start=2):
            question = (row["question"] or "").strip()
            expected = {value.strip().casefold() for value in (row["expected_articles"] or "").split("|")}
            if not question or "" in expected or ("none" in expected and len(expected) > 1):
                raise ValueError(f"Строка {line}: нужен вопрос и ожидаемые статьи либо None")
            questions.append((question, set() if expected == {"none"} else expected))
    if not questions:
        raise ValueError("В CSV нет вопросов")
    return questions


def _rate(value: float, count: int, fmt: str = ".2%") -> str:
    return format(value / count, fmt) if count else "—"


def _scores(values: list[float]) -> str:
    if not values:
        return "—"
    return f"{min(values):.4f} / {statistics.median(values):.4f} / {max(values):.4f}"


def _evaluate(
    questions: list[tuple[str, set[str]]], retriever: Retriever, store: EvaluationStore,
    settings: Settings, rewriter: PreparedRewriter | None, *, use_article_lookup: bool = False,
) -> list[str]:
    hits_at = dict.fromkeys(RECALL_AT, 0)
    rr_total = 0.0
    positives = negatives = refused = false_refusals = 0
    pos_scores: list[float] = []
    neg_scores: list[float] = []

    for question, expected in questions:
        store.best_score = None
        hits = retriever.retrieve(question, settings.candidate_k, rewriter, use_article_lookup=use_article_lookup)
        score = store.best_score
        if not expected:
            negatives += 1
            refused += not hits
            if score is not None:
                neg_scores.append(score)
            continue

        positives += 1
        if not hits:
            false_refusals += score is not None and score < settings.min_score
        if score is not None:
            pos_scores.append(score)

        rank = next(
            (i for i, hit in enumerate(hits, start=1) if (hit.article or hit.ref).casefold() in expected),
            None,
        )
        if rank is not None:
            rr_total += 1 / rank
            for k in RECALL_AT:
                hits_at[k] += rank <= k

    return [
        *(_rate(hits_at[k], positives) for k in RECALL_AT),
        _rate(rr_total, positives, ".4f"),
        _rate(refused, negatives),
        _rate(false_refusals, positives),
        _scores(pos_scores),
        _scores(neg_scores),
    ]


def main() -> None:
    settings = Settings(_env_file=None)
    parser = argparse.ArgumentParser(description="Сравнение вариантов поиска на размеченных вопросах")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.csv"))
    parser.add_argument("--qwen-url", default=os.environ.get("REWRITE_BASE_URL", "http://qwen:8080/v1"))
    parser.add_argument("--embedding-device", default=settings.embedding_device)
    parser.add_argument("--reranker-device", default=settings.reranker_model_device)
    parser.add_argument("--min-score", type=float, default=settings.min_score)
    parser.add_argument("--heading", action=argparse.BooleanOptionalAction)
    parser.add_argument("--hybrid", action=argparse.BooleanOptionalAction)
    parser.add_argument("--max-chunk-chars", type=int)
    parser.add_argument("--embedding-model")
    args = parser.parse_args()

    if not 0 <= args.min_score <= 1:
        parser.error("--min-score должен быть от 0 до 1")
    settings = settings.model_copy(update={"min_score": args.min_score})
    small = os.environ.get("EMBEDDING_MODEL", "models/multilingual-e5-small")
    base = os.environ.get("EMBEDDING_BASE_MODEL", "models/multilingual-e5-base")
    variants = [
        Variant(small, hybrid=False, rewrite=False),
        Variant(small, rewrite=False),
        Variant(small, rewrite=False, use_article_lookup=True),
        Variant(small, hybrid=False),
        Variant(small),
        Variant(small, use_article_lookup=True, current=True),
        Variant(small, heading=False),
        Variant(small, max_chars=500),
        Variant(small, max_chars=1500),
        Variant(base),
    ]
    if any(v is not None for v in (args.heading, args.hybrid, args.max_chunk_chars, args.embedding_model)):
        variants = [
            Variant(
                args.embedding_model or settings.embedding_model,
                hybrid=settings.use_hybrid if args.hybrid is None else args.hybrid, rewrite=False,
                heading=args.heading is not False,
                max_chars=settings.max_chunk_chars if args.max_chunk_chars is None else args.max_chunk_chars,
            ),
        ]
    if any(variant.max_chars < settings.min_chunk_chars for variant in variants):
        parser.error("Лимит чанка должен быть не меньше MIN_CHUNK_CHARS")
    try:
        questions = _read_questions(args.questions)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    units = parse(load_text(settings.source_path))
    if not units:
        parser.error("Исходный текст не дал ни одного фрагмента")
    rewriter = None
    if any(variant.rewrite for variant in variants):
        print("Запрашиваю переформулировки у Qwen", file=sys.stderr, flush=True)
        rewriter = PreparedRewriter(questions, args.qwen_url, settings.rewrite_model, settings.rewrite_max_tokens)
    reranker = CrossEncoder(settings.reranker_model, device=args.reranker_device)
    embedder: Embedder | None = None
    indexes: dict[tuple[int, bool], EvaluationStore] = {}
    rows = [[
        "Вариант", "Recall@1", "Recall@3", "Recall@5", "MRR", "Refusal accuracy", "False refusal",
        "Скоры позитивных (min/median/max)", "Скоры негативных (min/median/max)",
    ]]
    for i, variant in enumerate(variants, start=1):
        if embedder is None or embedder.model_name != variant.model:
            embedder = Embedder(variant.model, args.embedding_device)
            indexes.clear()
        key = (variant.max_chars, variant.heading)
        if key not in indexes:
            chunks = build_chunks(units, settings.min_chunk_chars, variant.max_chars)
            store = EvaluationStore(None, f"evaluation-{i}")
            texts = [chunk.embed_text if variant.heading else chunk.quote for chunk in chunks]
            store.upsert(chunks, embedder.embed_documents(texts))
            indexes[key] = store
        store = indexes[key]
        run_settings = settings.model_copy(update={"use_hybrid": variant.hybrid})
        retriever = Retriever(embedder, store, reranker, run_settings)
        print(f"Проверяю {variant.label}", file=sys.stderr, flush=True)
        metrics = _evaluate(
            questions, retriever, store, run_settings, rewriter if variant.rewrite else None,
            use_article_lookup=variant.use_article_lookup,
        )
        rows.append([variant.label, *metrics])

    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())


if __name__ == "__main__":
    setup_logging()
    main()
