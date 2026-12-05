import re
from dataclasses import dataclass
from math import ceil

from app.ingest.parser import Unit

RE_SENTENCE = re.compile(
    r"(?<=[.;])\s+(?=[А-ЯЁA-Z«(\d])"
    r"|(?<=[:.;])\s+(?=[А-ЯЁа-яё](?:\.\d+)*\))"
)


@dataclass(frozen=True)
class Chunk:
    id: str
    embed_text: str
    quote: str
    ref: str
    chapter: int | None
    chapter_title: str | None
    article: str | None
    part: int | None
    kind: str


def _kind(u: Unit) -> str:
    if u.article == "65" and u.part == 1:
        return "enumeration"
    if u.article:
        return "article"
    return "transitional" if u.section == "второй" else "preamble"


def _ref(u: Unit, parts: list[int | None]) -> str:
    known = [p for p in parts if p is not None]
    if u.article:
        base = f"Статья {u.article}"
        if not known:
            return base
        if len(known) == 1:
            return f"{base}, часть {known[0]}"
        return f"{base}, части {known[0]}-{known[-1]}"
    if _kind(u) == "transitional":
        if not known:
            return "Раздел второй"
        if len(known) == 1:
            return f"Раздел второй, пункт {known[0]}"
        return f"Раздел второй, пункты {known[0]}-{known[-1]}"
    return "Преамбула"


def _base_id(u: Unit, parts: list[int | None]) -> str:
    known = [p for p in parts if p is not None]
    suffix = f"-p-{known[0]}" if known else ""
    if u.article:
        return f"art-{u.article}{suffix}"
    if _kind(u) == "transitional":
        return f"trans{suffix or '-p-0'}"
    return "preamble"


def _split_long(text: str, limit: int) -> list[str]:
    sentences = RE_SENTENCE.split(text)
    pieces: list[str] = []
    cur: list[str] = []
    for sent in sentences:
        candidate = " ".join([*cur, sent])
        if cur and len(candidate) > limit:
            pieces.append(" ".join(cur))
            overlap = cur[-1]
            cur = []
            if len(overlap) + 1 + len(sent) <= limit:
                cur.append(overlap)
        cur.append(sent)
    if cur:
        pieces.append(" ".join(cur))
    return pieces or [text]


def _split_enumeration(text: str, limit: int) -> list[str]:
    pieces: list[str] = []
    while len(text) > limit:
        parts_left = ceil(len(text) / limit)
        target_length = len(text) / parts_left
        cuts = [match.start() + 1 for match in re.finditer(r"[,;]\s+", text)]
        cuts_within_limit = [cut for cut in cuts if cut <= limit]

        if cuts_within_limit:
            cut = min(cuts_within_limit, key=lambda cut: abs(cut - target_length))
        elif cuts:
            cut = cuts[0]
        else:
            break

        pieces.append(text[:cut])
        text = text[cut:].lstrip()

    if text:
        pieces.append(text)
    return pieces


def build_chunks(units: list[Unit], min_chars: int, max_chars: int) -> list[Chunk]:
    # 1) слияние коротких частей статьи и пунктов второго раздела
    merged: list[tuple[Unit, list[int | None]]] = []
    for unit in units:
        if merged:
            prev_unit, prev_parts = merged[-1]
            same_article = (
                prev_unit.article == unit.article and unit.article is not None
            )
            both_transitional = (
                prev_unit.section == "второй"
                and unit.section == "второй"
                and prev_unit.article is None
                and unit.article is None
            )
            if (same_article or both_transitional) and len(prev_unit.text) < min_chars:
                joined = Unit(
                    unit.section,
                    unit.chapter,
                    unit.chapter_title,
                    unit.article,
                    prev_parts[0],
                    f"{prev_unit.text} {unit.text}",
                )
                merged[-1] = (joined, [*prev_parts, unit.part])
                continue
        merged.append((unit, [unit.part]))

    # 2) разрезание длинных + сборка Chunk
    chunks: list[Chunk] = []
    for unit, parts in merged:
        ref = _ref(unit, parts)
        head = (
            f"Глава {unit.chapter}. {unit.chapter_title.rstrip('.').capitalize()}. "
            if unit.chapter and unit.chapter_title
            else ""
        )
        base = _base_id(unit, parts)
        kind = _kind(unit)
        if len(unit.text) <= max_chars:
            pieces = [unit.text]
        elif kind == "enumeration":
            pieces = _split_enumeration(unit.text, max_chars)
        else:
            pieces = _split_long(unit.text, max_chars)
        for idx, piece in enumerate(pieces, start=1):
            chunk_id = base if len(pieces) == 1 else f"{base}-{idx}"
            chunks.append(
                Chunk(
                    id=chunk_id,
                    embed_text=f"{head}{ref}. {piece}",
                    quote=piece,
                    ref=ref,
                    chapter=unit.chapter,
                    chapter_title=unit.chapter_title,
                    article=unit.article,
                    part=parts[0],
                    kind=kind,
                )
            )
    return chunks
