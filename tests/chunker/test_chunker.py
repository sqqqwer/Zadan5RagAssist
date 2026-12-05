from app.ingest.chunker import build_chunks
from app.ingest.parser import parse


def test_build_chunks():
    text = """Раздел первый
Глава 1. Основы конституционного строя
Статья 1
1. Короткая часть.
2. Продолжение первой части.
Статья 2
Первое предложение. Второе предложение. Третье предложение.
"""
    min_chars = 20
    max_chars = 50
    chunks = build_chunks(parse(text), min_chars, max_chars)

    assert chunks == build_chunks(parse(text), min_chars, max_chars)
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(min_chars <= len(chunk.quote) <= max_chars for chunk in chunks)

    merged, first, second = chunks
    assert merged.ref == "Статья 1, части 1-2"
    assert merged.quote == "Короткая часть. Продолжение первой части."
    assert (
        merged.embed_text
        == f"Глава 1. Основы конституционного строя. {merged.ref}. {merged.quote}"
    )
    assert first.quote == "Первое предложение. Второе предложение."
    assert second.quote == "Второе предложение. Третье предложение."
