from collections import OrderedDict

from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(
        self, model_name: str, device: str = "cpu", cache_size: int = 1024
    ) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        self._is_e5 = "e5" in model_name.lower()
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = cache_size

    @property
    def dim(self) -> int | None:
        return self._model.get_embedding_dimension()

    def _encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

    def embed_documents(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[float]]:
        prepared = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        return self._encode(prepared, batch_size)

    def embed_query(self, text: str) -> list[float]:
        key = text.strip().lower()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        prepared = f"query: {key}" if self._is_e5 else key
        vec = self._encode([prepared])[0]
        self._cache[key] = vec
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vec
