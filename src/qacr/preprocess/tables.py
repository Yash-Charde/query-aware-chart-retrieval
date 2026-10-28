"""Parse and serialize tables (DePlot output and gold CSVs share the "a | b" format)."""
from __future__ import annotations

import re

_NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|[-+]?\.\d+")


def normalize_deplot(text: str) -> str:
    """DePlot encodes newlines as "<0x0A>"; turn them back and tidy each row."""
    text = text.replace("<0x0A>", "\n")
    lines = [" | ".join(cell.strip() for cell in line.split("|")) for line in text.splitlines()]
    return "\n".join(line for line in lines if line.strip(" |"))


def split_title(text: str) -> tuple[str, list[str]]:
    lines = [l for l in (text or "").splitlines() if l.strip()]
    if lines and lines[0].upper().startswith("TITLE"):
        title = lines[0].split("|", 1)[1].strip() if "|" in lines[0] else ""
        return title, lines[1:]
    return "", lines


def parse_rows(text: str) -> list[list[str]]:
    """Table body as a list of cell lists (header row included, TITLE line removed)."""
    _, lines = split_title(text)
    return [[c.strip() for c in line.split("|")] for line in lines]


def table_for_encoding(text: str, max_rows: int = 30, keep_title: bool = True) -> str:
    """Compact text form fed to BGE: optional title, header, first max_rows rows."""
    title, lines = split_title(text or "")
    lines = lines[: max_rows + 1]
    if keep_title and title:
        lines = [f"Title: {title}"] + lines
    return "\n".join(lines)


def parse_number(cell: str) -> float | None:
    match = _NUM.search(cell.replace(" ", "")) if cell else None
    if not match:
        return None
    try:
        return float(match.group().replace(",", ""))
    except ValueError:
        return None


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.finditer(text or ""):
        try:
            out.append(float(m.group().replace(",", "")))
        except ValueError:
            pass
    return out


def table_numbers(text: str) -> list[float]:
    """Numeric cells of a table body (skips the header row and the label column)."""
    rows = parse_rows(text)
    vals = []
    for row in rows[1:]:
        for cell in row[1:]:
            v = parse_number(cell)
            if v is not None:
                vals.append(v)
    return vals


def number_f1(pred: str, gold: str, rel_tol: float = 0.05) -> dict:
    """Match numeric cells of a predicted table against the gold table.

    Each gold value can be matched once, within rel_tol relative error. Used to
    measure how often DePlot misreads charts that come with gold tables.
    """
    p, g = table_numbers(pred), table_numbers(gold)
    if not p and not g:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not p or not g:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    unused = sorted(g)
    hits = 0
    for v in p:
        tol = rel_tol * max(abs(v), 1e-9)
        best = min(range(len(unused)), key=lambda i: abs(unused[i] - v), default=None)
        if best is not None and abs(unused[best] - v) <= max(tol, 1e-6):
            hits += 1
            unused.pop(best)
    prec, rec = hits / len(p), hits / len(g)
    f1 = 0.0 if hits == 0 else 2 * prec * rec / (prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1}
