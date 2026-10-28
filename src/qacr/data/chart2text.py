"""Chart-to-Text loader (github.com/vis-nlp/Chart-to-text), Statista and Pew.

dataset_split/<split>_index_mapping.csv has a File_No column with entries like
"two_col-18658.txt" or "multi_col-6678.txt". two_col files live in the dataset
folder itself, multi_col files in its multiColumn/ subfolder. Each folder has
imgs/, captions/, titles/, data/ and a metadata.csv keyed by the same number.

Chart-to-Text has summaries rather than search queries, so a pseudo-query is
taken from the caption (first sentence by default) or the title.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .schema import make_chart, make_query
from .text import clean_text, csv_text_to_table, first_sentence, looks_like_query

log = logging.getLogger(__name__)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _resolve(root: Path, entry: str):
    name = entry.strip()
    if name.endswith(".txt"):
        name = name[:-4]
    kind, _, num = name.rpartition("-")
    base = root if kind == "two_col" else root / "multiColumn"
    return kind, num, base


def _load_metadata(base: Path) -> dict[str, dict]:
    path = base / "metadata.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(r["id"]): r for r in df.to_dict("records")} if "id" in df.columns else {}


def _gold_table(base: Path, num: str):
    csv_path = base / "data" / f"{num}.csv"
    if csv_path.exists():
        return csv_text_to_table(_read(csv_path))
    txt = _read(base / "data" / f"{num}.txt").strip()
    return txt or None


def pseudo_query(caption: str, title: str, field: str) -> str:
    if field == "title":
        return title
    if field == "caption":
        return caption
    return first_sentence(caption) or title


def prepare(root: str | Path, source: str, query_field: str = "first_sentence"):
    root = Path(root)
    metadata_cache: dict[Path, dict] = {}
    charts, queries, rejected = [], [], 0
    for split in ("train", "val", "test"):
        path = root / "dataset_split" / f"{split}_index_mapping.csv"
        if not path.exists():
            log.warning("missing %s", path)
            continue
        for entry in pd.read_csv(path, dtype=str)["File_No"].dropna():
            kind, num, base = _resolve(root, entry)
            if base not in metadata_cache:
                metadata_cache[base] = _load_metadata(base)
            meta_row = metadata_cache[base].get(num, {})
            # metadata.csv titles are cleaner than titles/*.txt (Pew's are often cut off)
            title = clean_text(meta_row.get("title")) or clean_text(_read(base / "titles" / f"{num}.txt"))
            caption = clean_text(_read(base / "captions" / f"{num}.txt"))
            chart_id = f"{source}/{kind}-{num}"
            metadata = {
                "x_axis": meta_row.get("xAxis", ""),
                "y_axis": meta_row.get("yAxis", ""),
                "chart_type": meta_row.get("chartType", ""),
            }
            charts.append(make_chart(
                chart_id, source, split, base / "imgs" / f"{num}.png",
                title=title, metadata=metadata, gold_table=_gold_table(base, num),
            ))
            text = pseudo_query(caption, title, query_field)
            if text and not looks_like_query(text):
                rejected += 1
                continue
            if text:
                queries.append(make_query(
                    f"{source}/{split}/{kind}-{num}", source, split, text, [chart_id],
                    extra={"query_field": query_field},
                ))
    if rejected:
        log.info("%s: dropped %d noisy pseudo-queries (charts kept as retrieval candidates)", source, rejected)
    return charts, queries
