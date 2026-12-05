import pytest

from app.ingest.loader import normalize


def test_normalize():
    text = "Статья\xa01\nРос\u00adсийская Федерация"

    assert normalize(text) == "Статья 1\nРоссийская Федерация"


@pytest.mark.parametrize("line_end", ["\n", "\r\n", "\r"])
def test_normalize_line_endings(line_end):
    text = line_end.join(
        ["Глава 1. Основы конституционного строя", "Статья 1", "Статья 67.1"]
    )

    assert (
        normalize(text)
        == "Глава 1. Основы конституционного строя\nСтатья 1\nСтатья 67.1"
    )


def test_normalize_blank_lines():
    text = "\r\nСтатья 1\r\n\r\n  \n\t\rСтатья 2\r\n"

    assert normalize(text) == "Статья 1\n\nСтатья 2"


def test_normalize_spaces():
    text = " \tГлава  1. Основы конституционного строя  \n  Статья \t\t 67.1\t "

    assert normalize(text) == "Глава 1. Основы конституционного строя\nСтатья 67.1"


def test_normalize_dashes():
    text = "‐ ‑ ‒ – — ―"

    assert normalize(text) == "- - - - — —"


def test_normalize_quotes():
    text = "«Россия» “Россия” „Россия” ‘Россия’"

    assert normalize(text) == '"Россия" "Россия" "Россия" "Россия"'


def test_normalize_footnotes():
    text = "Статья 1\nРоссийская Федерация <1>.\n------\n<1> Текст сноски.\n\nСтатья 2"

    assert normalize(text) == "Статья 1\nРоссийская Федерация.\n\nСтатья 2"


def test_normalize_consultant_note():
    text = "Статья 1\n\nКонсультантПлюс: примечание.\nТекст примечания.\n\nСтатья 2"

    assert normalize(text) == "Статья 1\n\nСтатья 2"
