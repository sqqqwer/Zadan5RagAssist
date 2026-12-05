import re
import unicodedata
from pathlib import Path

_SOFT_HYPHEN = "­"
_DASHES = {"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "—", "―": "—"}
_QUOTE_MARKS = {"«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "‘": '"', "’": '"'}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)

    text = text.replace(_SOFT_HYPHEN, "")
    text = re.sub(r" <[^<>\n]{1,2}>", "", text)

    for src, dst in _DASHES.items():
        text = text.replace(src, dst)

    for src, dst in _QUOTE_MARKS.items():
        text = text.replace(src, dst)

    text = re.sub(
        r"(?im)^[ \t]*Консультант[ \t]*Плюс[ \t]*:[ \t]*примечание\.[ \t]*\n[^\n]*",
        "",
        text,
    )

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = re.sub(r"(?m)^[ \t]*-{6,}[ \t]*(?:\n[ \t]*<[^<>\n]+>.*)+", "", text)

    text = re.sub(r"[\t]+", " ", text)
    text = re.sub(r"[ ]+", " ", text)

    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        raise ValueError(f"Пустой файл источника:{path}")
    return normalize(raw)
