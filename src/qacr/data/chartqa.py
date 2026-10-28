"""ChartQA loader (github.com/vis-nlp/ChartQA, folder "ChartQA Dataset").

Layout: <split>/<split>_augmented.json (and _human.json) with rows
{"imgname", "query", "label"}, images in <split>/png/, gold tables in <split>/tables/.
The augmented training split has 20,901 questions, matching the proposal.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .schema import make_chart, make_query
from .text import csv_text_to_table

log = logging.getLogger(__name__)
SOURCE = "chartqa"


def prepare(root: str | Path, use_human: bool = False):
    root = Path(root)
    charts: dict[str, dict] = {}
    queries: list[dict] = []
    for split in ("train", "val", "test"):
        subsets = ["augmented"] + (["human"] if use_human else [])
        for subset in subsets:
            path = root / split / f"{split}_{subset}.json"
            if not path.exists():
                log.warning("missing %s", path)
                continue
            with open(path) as f:
                rows = json.load(f)
            for i, row in enumerate(rows):
                stem = Path(row["imgname"]).stem
                chart_id = f"{SOURCE}/{split}/{stem}"
                if chart_id not in charts:
                    table_path = root / split / "tables" / f"{stem}.csv"
                    gold = None
                    if table_path.exists():
                        gold = csv_text_to_table(table_path.read_text(encoding="utf-8", errors="replace"))
                    charts[chart_id] = make_chart(
                        chart_id, SOURCE, split, root / split / "png" / row["imgname"], gold_table=gold
                    )
                queries.append(make_query(
                    f"{SOURCE}/{split}/{subset}/{i}", SOURCE, split, row["query"], [chart_id],
                    extra={"answer": row.get("label"), "subset": subset},
                ))
    return list(charts.values()), queries
