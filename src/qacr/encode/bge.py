"""Encode queries, descriptions, tables and metadata with frozen BGE (once, cached).

    python -m qacr.encode.bge --source chartqa
    python -m qacr.encode.bge --source crbench --fields query desc table meta

Output: cache/<source>/emb/<field>.npy (float16, L2-normalized) + <field>.ids.json.

Note on the proposal's "separate table encoder initialized from the same
checkpoint": while BGE stays frozen, a shared and a separate copy give
identical vectors, so each text is encoded once here. The branches differ
through their own trained projection heads. A separate copy only matters if
the backbone is fine-tuned later (e.g. with LoRA).
"""
from __future__ import annotations

import logging

import numpy as np
from tqdm import tqdm

from ..config import base_parser, load_config
from ..io import load_charts, load_queries, load_text_cache, resolve_device, save_embeddings
from ..preprocess.tables import table_for_encoding

log = logging.getLogger(__name__)
FIELDS = ["query", "desc", "table", "gold_table", "meta"]


class BGEEncoder:
    """CLS-pooled, L2-normalized BGE embeddings (the pooling BGE was trained with)."""

    def __init__(self, model_name: str, device: str = "auto", max_length: int = 512):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        self.max_length = max_length

    def encode(self, texts: list[str], batch_size: int = 128, show_progress: bool = True) -> np.ndarray:
        out = []
        it = range(0, len(texts), batch_size)
        for i in tqdm(it, desc="bge", disable=not show_progress):
            batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                   max_length=self.max_length, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                cls = self.model(**batch).last_hidden_state[:, 0]
                cls = self.torch.nn.functional.normalize(cls.float(), dim=-1)
            out.append(cls.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size), np.float32)


def metadata_text(chart: dict, transcription: str | None = None) -> str:
    md = chart.get("metadata") or {}
    parts = []
    if chart.get("title"):
        parts.append(f"Title: {chart['title']}")
    if md.get("x_axis") and not str(md["x_axis"]).startswith("Unnamed"):
        parts.append(f"X-axis: {md['x_axis']}")
    if md.get("y_axis"):
        parts.append(f"Y-axis: {md['y_axis']}")
    if transcription:
        parts.append(transcription)
    return "\n".join(parts)


def texts_for_field(cfg, source: str, field: str) -> tuple[list[str], list[str]]:
    """Return (ids, texts) for one field; items without text are left out."""
    if field == "query":
        qs = load_queries(cfg, source)
        prefix = cfg.bge.query_instruction or ""
        return [q["query_id"] for q in qs], [prefix + q["text"] for q in qs]
    charts = load_charts(cfg, source)
    if field == "desc":
        cache = load_text_cache(cfg, source, "qwen_describe", "text")
        pairs = [(c["chart_id"], cache.get(c["chart_id"], "")) for c in charts]
    elif field == "table":
        cache = load_text_cache(cfg, source, "deplot", "table")
        pairs = [(c["chart_id"], table_for_encoding(cache[c["chart_id"]], cfg.table.max_rows, cfg.table.keep_title))
                 if c["chart_id"] in cache else (c["chart_id"], "") for c in charts]
    elif field == "gold_table":
        pairs = [(c["chart_id"], table_for_encoding(c.get("gold_table") or "", cfg.table.max_rows, cfg.table.keep_title))
                 for c in charts]
    elif field == "meta":
        cache = load_text_cache(cfg, source, "qwen_metadata", "text")
        pairs = [(c["chart_id"], metadata_text(c, cache.get(c["chart_id"]))) for c in charts]
    else:
        raise ValueError(field)
    missing = sum(1 for _, t in pairs if not t.strip())
    if missing:
        log.warning("%s/%s: %d of %d charts have no text and are skipped", source, field, missing, len(pairs))
    pairs = [(i, t) for i, t in pairs if t.strip()]
    return [i for i, _ in pairs], [t for _, t in pairs]


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = base_parser("Encode texts with frozen BGE")
    parser.add_argument("--source", required=True)
    parser.add_argument("--fields", nargs="+", default=["query", "desc", "table", "gold_table", "meta"], choices=FIELDS)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    encoder = BGEEncoder(cfg.bge.model, cfg.train.device, cfg.bge.max_length)
    for field in args.fields:
        ids, texts = texts_for_field(cfg, args.source, field)
        if not ids:
            log.warning("%s/%s: nothing to encode", args.source, field)
            continue
        save_embeddings(cfg, args.source, field, ids, encoder.encode(texts, cfg.bge.batch_size))
        print(f"{args.source}/{field}: {len(ids)} vectors")


if __name__ == "__main__":
    main()
