"""Load cached embeddings into aligned arrays for training and evaluation."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..io import load_charts, load_embeddings, load_queries, load_text_cache, read_lines
from ..preprocess.reliability import FEATURE_NAMES, reliability_features

log = logging.getLogger(__name__)


def _lookup(cfg, source, field):
    loaded = load_embeddings(cfg, source, field)
    if loaded is None:
        return {}, None
    ids, emb = loaded
    return {cid: i for i, cid in enumerate(ids)}, emb


class ChartStore:
    """All charts having both a configured semantic vector and a table vector.

    Arrays (row i = chart ids[i]):
        H_sem   configured semantic vector: desc or siglip2_image
        H_tab   BGE vector of the DePlot table (or the gold table, table_field="gold_table")
        H_meta  BGE vector of the metadata text (zeros if missing)
        R       reliability features of the table
    """

    def __init__(self, cfg, sources, split=None, exclude=None, table_field="table"):
        exclude = exclude or set()
        ids, sem, tab, meta, rel, srcs, paths = [], [], [], [], [], [], []
        semantic_field = cfg.get("semantic_field", "desc")

        for source in sources:
            charts = [c for c in load_charts(cfg, source)
                      if (split is None or c["split"] == split) and c["chart_id"] not in exclude]
            sem_ix, sem_emb = _lookup(cfg, source, semantic_field)
            tab_ix, tab_emb = _lookup(cfg, source, table_field)
            meta_ix, meta_emb = _lookup(cfg, source, "meta")
            if sem_emb is None or tab_emb is None:
                raise FileNotFoundError(
                    f"missing {semantic_field}/{table_field} embeddings for {source}"
                )
            tables = load_text_cache(cfg, source, "deplot", "table")
            descs = load_text_cache(cfg, source, "qwen_describe", "text")
            dim = sem_emb.shape[1]
            kept = 0
            for c in charts:
                cid = c["chart_id"]
                if cid not in sem_ix or cid not in tab_ix:
                    continue
                kept += 1
                ids.append(cid)
                srcs.append(source)
                paths.append(c["image_path"])
                sem.append(sem_emb[sem_ix[cid]])
                tab.append(tab_emb[tab_ix[cid]])
                meta.append(meta_emb[meta_ix[cid]] if cid in meta_ix else np.zeros(dim, np.float32))
                table_text = c.get("gold_table") if table_field == "gold_table" else tables.get(cid, "")
                rel.append(reliability_features(table_text or "", descs.get(cid)))
            if kept < len(charts):
                log.warning(
                    "%s/%s: %d of %d charts lack %s or %s vectors and are left out",
                    source, split, len(charts) - kept, len(charts),
                    semantic_field, table_field,
                )
        if not ids:
            raise ValueError(f"no charts loaded for {sources} split={split}")
        self.ids = ids
        self.index = {cid: i for i, cid in enumerate(ids)}
        self.sources = np.array(srcs)
        self.image_paths = paths
        self.H_sem = np.stack(sem).astype(np.float32)
        self.H_tab = np.stack(tab).astype(np.float32)
        self.H_meta = np.stack(meta).astype(np.float32)
        self.R = np.stack(rel).astype(np.float32)
        self.feature_names = FEATURE_NAMES
        self.semantic_field = semantic_field

    def __len__(self):
        return len(self.ids)


class QuerySet:
    """Queries whose relevant charts are present in a ChartStore."""

    def __init__(self, cfg, sources, split, store: ChartStore):
        self.ids, self.texts, self.srcs, self.kinds = [], [], [], []
        self.positives, self.relevance, self.candidates, H = [], [], [], []
        dropped = 0
        for source in sources:
            q_ix, q_emb = _lookup(cfg, source, "query")
            if q_emb is None:
                raise FileNotFoundError(f"missing query embeddings for {source}; run qacr.encode.bge")
            for q in load_queries(cfg, source):
                if split is not None and q["split"] != split:
                    continue
                pos = [store.index[c] for c in q["positives"] if c in store.index]
                if not pos or q["query_id"] not in q_ix:
                    dropped += 1
                    continue
                grades = q.get("relevance") or {}
                self.ids.append(q["query_id"])
                self.texts.append(q["text"])
                self.srcs.append(source)
                self.kinds.append(q.get("kind"))
                self.positives.append(pos)
                self.relevance.append({store.index[c]: float(grades.get(c, 1.0)) for c in q["positives"] if c in store.index})
                cands = (q.get("extra") or {}).get("candidates")
                cands = [store.index[c] for c in cands if c in store.index] if cands else []
                self.candidates.append(cands if len(cands) > 1 else None)  # look-alike group (CRBench)
                H.append(q_emb[q_ix[q["query_id"]]])
        if dropped:
            log.warning("%s/%s: dropped %d queries whose charts are missing", sources, split, dropped)
        if not self.ids:
            raise ValueError(f"no queries loaded for {sources} split={split}")
        self.H = np.stack(H).astype(np.float32)
        self.srcs = np.array(self.srcs)

    def __len__(self):
        return len(self.ids)


def excluded_ids(cfg) -> set[str]:
    return read_lines(Path(cfg.paths.processed) / "excluded_charts.txt")
