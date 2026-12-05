import re
from dataclasses import dataclass

RE_SECTION = re.compile(r"^Раздел\s+(первый|второй)\b", re.IGNORECASE)
RE_CHAPTER = re.compile(r"^Глава\s+(\d+)\.?\s*(.*)$", re.IGNORECASE)
RE_ARTICLE = re.compile(
    r"^Статья\s+(\d+(?:\.\d+)?)(?:\.\s+(.+)|\.?\s*)$", re.IGNORECASE
)
RE_PART = re.compile(r"^(\d+)\.\s+(.+)$", re.DOTALL)


@dataclass(frozen=True)
class Unit:
    section: str | None  # "первый" / "второй"
    chapter: int | None
    chapter_title: str | None
    article: str | None  # "3", "67.1"
    part: int | None  # номер части/пункта, None если нет нумерации
    text: str


def parse(text: str) -> list[Unit]:
    lines = [line for line in text.split("\n") if line.strip()]
    if lines and lines[0].lower() == "конституция российской федерации":
        lines = lines[1:]

    units: list[Unit] = []

    section: str | None = None
    chapter: int | None = None
    chapter_title: str | None = None
    article: str | None = None
    part: int | None = None

    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        body = " ".join(buf).strip()
        if body:
            units.append(Unit(section, chapter, chapter_title, article, part, body))
        buf = []

    i = 0
    while i < len(lines):
        line = lines[i]

        if m := RE_SECTION.match(line):
            flush()
            section, chapter, chapter_title, article, part = (
                m.group(1).lower(),
                None,
                None,
                None,
                None,
            )
            i += 1
            if (
                section == "второй"
                and i < len(lines)
                and lines[i].lower() == "заключительные и переходные положения"
            ):
                i += 1
            continue

        if m := RE_CHAPTER.match(line):
            flush()

            chapter = int(m.group(1))

            inline_title = m.group(2).strip()
            if inline_title:
                chapter_title = inline_title
                i += 1
            else:
                chapter_title = lines[i + 1].strip() if i + 1 < len(lines) else ""
                i += 2
            article, part = None, None
            continue

        if m := RE_ARTICLE.match(line):
            flush()
            article, part = m.group(1), None
            if m.group(2):
                buf.append(m.group(2).strip())
            i += 1
            continue

        if m := RE_PART.match(line):
            flush()
            part = int(m.group(1))
            buf = [m.group(2).strip()]
            i += 1
            continue

        buf.append(line.strip())
        i += 1

    flush()
    return units
