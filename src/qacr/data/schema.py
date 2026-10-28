"""Shared record formats.

Every source is converted to two files in data/processed/<source>/:

charts.jsonl, one row per chart image:
    chart_id     unique id, prefixed by the source ("chartqa/train/two_col_1")
    source       chartqa | c2t_statista | c2t_pew | crbench
    split        train | val | test
    image_path   path to the PNG/JPG
    title        chart title if the dataset provides one, else ""
    metadata     dict: x_axis, y_axis, chart_type, ... (for the metadata baseline)
    gold_table   ground-truth table as "a | b" rows if available, else null

queries.jsonl, one row per query:
    query_id     unique id
    source, split
    text         the natural-language query
    positives    list of relevant chart_ids
    relevance    optional {chart_id: grade} for graded relevance (defaults to 1)
    kind         optional query label (CRBench precise / fuzzy)
    extra        anything else worth keeping (answer, subset, ...)
"""
from __future__ import annotations


def make_chart(chart_id, source, split, image_path, title="", metadata=None, gold_table=None):
    return {
        "chart_id": chart_id,
        "source": source,
        "split": split,
        "image_path": str(image_path),
        "title": title or "",
        "metadata": metadata or {},
        "gold_table": gold_table,
    }


def make_query(query_id, source, split, text, positives, relevance=None, kind=None, extra=None):
    return {
        "query_id": query_id,
        "source": source,
        "split": split,
        "text": text,
        "positives": list(positives),
        "relevance": relevance,
        "kind": kind,
        "extra": extra or {},
    }
