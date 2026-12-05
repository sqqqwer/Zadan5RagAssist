import re

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]
from snowballstemmer import russian_stemmer  # type: ignore[import-untyped]

RE_TOKEN = re.compile(r"[а-яёa-z0-9]+")


def tokenize(text: str) -> list[str]:
    words = RE_TOKEN.findall(text.lower())
    stemmer = russian_stemmer.RussianStemmer()
    return stemmer.stemWords(words)


class BM25Index:
    def __init__(self, ids: list[str], texts: list[str]) -> None:
        self.ids = ids
        self._bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(scores, self.ids), key=lambda p: -p[0])
        return [doc_id for score, doc_id in ranked[:k] if score > 0]
