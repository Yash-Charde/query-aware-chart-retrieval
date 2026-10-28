"""Convert raw datasets into data/processed/<source>/{charts,queries}.jsonl.

    python -m qacr.data.prepare --source chartqa c2t_statista c2t_pew crbench
"""
from __future__ import annotations

import logging
from collections import Counter

from ..config import base_parser, load_config
from ..io import processed_dir, write_jsonl
from . import chart2text, chartqa, crbench

ALL_SOURCES = ["chartqa", "c2t_statista", "c2t_pew", "crbench"]


def prepare_source(cfg, source: str):
    d = cfg.data
    if source == "chartqa":
        return chartqa.prepare(d.chartqa.root, use_human=d.chartqa.use_human)
    if source in ("c2t_statista", "c2t_pew"):
        return chart2text.prepare(d[source].root, source, d[source].get("query_field") or d.c2t_query_field)
    if source == "crbench":
        return crbench.prepare(d.crbench.root, d.crbench)
    raise ValueError(f"unknown source {source}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = base_parser("Prepare datasets into the shared format")
    parser.add_argument("--source", nargs="+", default=ALL_SOURCES, choices=ALL_SOURCES)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    for source in args.source:
        charts, queries = prepare_source(cfg, source)
        out = processed_dir(cfg, source)
        write_jsonl(out / "charts.jsonl", charts)
        write_jsonl(out / "queries.jsonl", queries)
        c_split = Counter(c["split"] for c in charts)
        q_split = Counter(q["split"] for q in queries)
        print(f"{source}: charts {dict(c_split)} | queries {dict(q_split)} -> {out}")


if __name__ == "__main__":
    main()
