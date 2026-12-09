"""Second-stage reranking with a cross-encoder (no training, no tuning on the test set).

A first-stage method (e.g. zs_desc) retrieves the top `rerank.top_k` charts for each query.
A cross-encoder then reads the query and each candidate chart's text together (by default the
title/axis transcription followed by the Qwen description) and re-orders those candidates.
Charts below `top_k` keep their first-stage order.

Used by qacr.evaluate.run through method names like `rerank_zs_desc` or `rerank_fuse_desc_meta`.
"""
from __future__ import annotations

import logging

import numpy as np
from tqdm import tqdm

from ..encode.bge import metadata_text
from ..io import load_charts, load_text_cache, resolve_device

log = logging.getLogger(__name__)


class CrossEncoder:
    """Scores (query, document) pairs with a sequence-classification model such as BAAI/bge-reranker-v2-m3."""

    def __init__(self, model_name: str, device: str = "auto", max_length: int = 512, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = resolve_device(device)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=dtype)
        self.model = self.model.to(self.device).eval()
        self.max_length = max_length
        self.batch_size = batch_size

    def score(self, queries: list[str], docs: list[str], show_progress: bool = True) -> np.ndarray:
        out = []
        for s in tqdm(range(0, len(queries), self.batch_size), desc="rerank", disable=not show_progress):
            batch = self.tokenizer(queries[s:s + self.batch_size], docs[s:s + self.batch_size], padding=True,
                                   truncation="only_second", max_length=self.max_length,
                                   return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**batch).logits.float()
            # one output = relevance score (bge rerankers); two = (not relevant, relevant)
            out.append((logits[:, 0] if logits.shape[1] == 1 else logits[:, -1] - logits[:, 0]).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def chart_texts(cfg, source: str, chart_ids: list[str], fields=("meta", "desc")) -> list[str]:
    """The text the cross-encoder reads for each chart."""
    charts = {c["chart_id"]: c for c in load_charts(cfg, source)}
    descs = load_text_cache(cfg, source, "qwen_describe", "text") if "desc" in fields else {}
    metas = load_text_cache(cfg, source, "qwen_metadata", "text") if "meta" in fields else {}
    tables = load_text_cache(cfg, source, "deplot", "table") if "table" in fields else {}
    out = []
    for cid in chart_ids:
        parts = []
        for f in fields:
            if f == "meta":
                parts.append(metadata_text(charts[cid], metas.get(cid)))
            elif f == "desc":
                parts.append(descs.get(cid, ""))
            elif f == "table":
                parts.append(tables.get(cid, ""))
            else:
                raise ValueError(f"unknown rerank field {f}")
        out.append("\n".join(p for p in parts if p and p.strip()))
    return out


def rerank(scorer: CrossEncoder, query_texts: list[str], docs: list[str], base_top: np.ndarray, k: int,
           candidates: list[list[int] | None]):
    """Rerank each query's first-stage top-k; also score its look-alike group (for group top-1).

    Returns (new_top, pair_scores) where pair_scores[i] = {chart index: cross-encoder score}.
    """
    wanted = []
    for i, row in enumerate(base_top):
        ids = set(int(c) for c in row[:k]) | set(candidates[i] or [])
        wanted.append(sorted(ids))
    qs = [query_texts[i] for i, ids in enumerate(wanted) for _ in ids]
    ds = [docs[c] for ids in wanted for c in ids]
    log.info("cross-encoder: scoring %d query-chart pairs", len(qs))
    flat = scorer.score(qs, ds)
    pair_scores, pos = [], 0
    for ids in wanted:
        pair_scores.append(dict(zip(ids, flat[pos:pos + len(ids)].tolist())))
        pos += len(ids)
    new_top = []
    for i, row in enumerate(base_top):
        head = sorted((int(c) for c in row[:k]), key=lambda c: -pair_scores[i][c])
        new_top.append(head + [int(c) for c in row[k:]])
    return np.array(new_top), pair_scores


def pair_score_fn(pair_scores: list[dict], n_charts: int):
    """score_fn(start, end) over all charts: cross-encoder scores where known, very low elsewhere."""
    def score_fn(s, e):
        out = np.full((e - s, n_charts), -1e9, dtype=np.float32)
        for r, i in enumerate(range(s, e)):
            for c, v in pair_scores[i].items():
                out[r, c] = v
        return out
    return score_fn
