import argparse

from app.config import get_settings
from app.ingest.chunker import build_chunks
from app.ingest.loader import load_text
from app.ingest.parser import parse
from app.logger.config import setup_logging
from app.search.embedder import Embedder
from app.search.store import ChromaStore


def main() -> None:
    settings = get_settings()

    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true")
    args = ap.parse_args()

    text = load_text(settings.source_path)
    units = parse(text)
    chunks = build_chunks(units, settings.min_chunk_chars, settings.max_chunk_chars)
    print(f"единиц:{len(units)}, чанков:{len(chunks)}")

    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), "неуникальные id чанков"

    store = ChromaStore(settings.chroma_path, settings.chroma_collection_name)
    if args.recreate:
        store.recreate(settings.chroma_collection_name)

    embedder = Embedder(settings.embedding_model, settings.embedding_device)
    vectors = embedder.embed_documents([c.embed_text for c in chunks])
    store.upsert(chunks, vectors)
    print(f"в коллекции:{store.count()} записей, dim={embedder.dim}")


if __name__ == "__main__":
    setup_logging()
    main()
