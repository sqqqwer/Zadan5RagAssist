from pathlib import Path

import pytest

from app.ingest.chunker import build_chunks
from app.ingest.loader import load_text
from app.ingest.parser import Unit, parse


@pytest.fixture
def constitution_fragment():
    return """Мы, многонациональный народ Российской Федерации.
Раздел первый
Глава 1. Основы конституционного строя
Статья 1
1. Российская Федерация есть демократическое государство.
2. Наименования Российская Федерация и Россия равнозначны.
Статья 2
Человек, его права и свободы являются высшей ценностью.
Глава 3
Федеративное устройство
Статья 67.1
1. Российская Федерация является правопреемником СССР на своей территории.
Раздел второй
Заключительные и переходные положения
1. Конституция вступает в силу со дня официального опубликования.
2. Ранее действовавшие законы применяются в установленном порядке.
"""


def test_parse_constitution_fragment(constitution_fragment):
    units = parse(constitution_fragment)

    assert units == [
        Unit(
            None,
            None,
            None,
            None,
            None,
            "Мы, многонациональный народ Российской Федерации.",
        ),
        Unit(
            "первый",
            1,
            "Основы конституционного строя",
            "1",
            1,
            "Российская Федерация есть демократическое государство.",
        ),
        Unit(
            "первый",
            1,
            "Основы конституционного строя",
            "1",
            2,
            "Наименования Российская Федерация и Россия равнозначны.",
        ),
        Unit(
            "первый",
            1,
            "Основы конституционного строя",
            "2",
            None,
            "Человек, его права и свободы являются высшей ценностью.",
        ),
        Unit(
            "первый",
            3,
            "Федеративное устройство",
            "67.1",
            1,
            "Российская Федерация является правопреемником СССР на своей территории.",
        ),
        Unit(
            "второй",
            None,
            None,
            None,
            1,
            "Конституция вступает в силу со дня официального опубликования.",
        ),
        Unit(
            "второй",
            None,
            None,
            None,
            2,
            "Ранее действовавшие законы применяются в установленном порядке.",
        ),
    ]


@pytest.fixture(scope="module")
def constitution_units():
    source = Path(__file__).resolve().parents[2] / "data/raw/constitution.txt"
    return parse(load_text(source))


def test_parse_constitution(constitution_units):
    units = constitution_units
    articles = {unit.article for unit in units if unit.article is not None}

    assert {"1", "67.1", "137"} <= articles
    assert set(map(str, range(1, 138))) <= articles
    assert all(unit.chapter is not None for unit in units if unit.article is not None)
    assert [unit.part for unit in units if unit.article == "3"] == [1, 2, 3, 4]
    assert all(unit.text.strip() for unit in units)


def test_parse_article_65_enumeration(constitution_units):
    units = [unit for unit in constitution_units if unit.article == "65"]

    assert [(unit.chapter, unit.part) for unit in units] == [(3, 1), (3, 2)]
    first, second = units
    assert first.text.startswith(
        "В составе Российской Федерации находятся субъекты Российской Федерации:"
    )
    assert first.text.endswith("Ямало-Ненецкий автономный округ.")

    chunks = build_chunks(units, min_chars=200, max_chars=900)
    enumeration = [chunk for chunk in chunks if chunk.part == 1]

    assert len(enumeration) > 1
    assert all(chunk.kind == "enumeration" for chunk in enumeration)
    assert " ".join(chunk.quote for chunk in enumeration) == first.text
    assert [(chunk.kind, chunk.quote) for chunk in chunks if chunk.part == 2] == [
        ("article", second.text)
    ]
