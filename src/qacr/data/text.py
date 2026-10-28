"""Text clean-up helpers for chart captions, titles and tables."""
from __future__ import annotations

import csv
import io
import re

_SPACE_BEFORE_PUNCT = re.compile(r"\s+([?.!,;:%)\]])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[])\s+")
_SENT_SPLIT = re.compile(r"(?<=[.?!])\s+(?=[A-Z0-9\"'])")


def clean_text(text: str | None) -> str:
    """Undo Chart-to-Text's tokenized spacing ("users ?" -> "users?") and squeeze whitespace."""
    if not text:
        return ""
    text = " ".join(text.split())
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN.sub(r"\1", text)
    text = text.replace(" 's", "'s").replace(" n't", "n't")
    return text.strip()


def first_sentence(text: str, min_words: int = 5) -> str:
    """First sentence of a caption; joins the second one if the first is very short."""
    sentences = [s.strip() for s in _SENT_SPLIT.split(clean_text(text)) if s.strip()]
    if not sentences:
        return ""
    out = sentences[0]
    if len(out.split()) < min_words and len(sentences) > 1:
        out = f"{out} {sentences[1]}"
    return out


def csv_text_to_table(text: str) -> str:
    """Turn CSV text into the same "a | b" row format DePlot produces."""
    rows = list(csv.reader(io.StringIO(text.strip())))
    return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows if row)


def normalize_title(title: str | None) -> str:
    return re.sub(r"[^a-z0-9 ]", "", clean_text(title).lower()).strip()


def looks_like_query(text: str, min_words: int = 3, max_words: int = 30, max_numeric: float = 0.3) -> bool:
    """Reject pseudo-queries that are garbled OCR (many bare numbers) or not query-sized."""
    words = text.split()
    if not min_words <= len(words) <= max_words:
        return False
    def is_number(w):
        w = w.strip(".,;:%()$*")
        return bool(w) and any(ch.isdigit() for ch in w) and not re.fullmatch(r"(1[89]|20)\d\d", w)
    numeric = sum(1 for w in words if is_number(w))
    return len(words) < 6 or numeric / len(words) <= max_numeric
