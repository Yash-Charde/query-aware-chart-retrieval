"""Evaluate baselines and trained checkpoints (Section 4 of the proposal).

    python -m qacr.evaluate.run --checkpoints runs/*/best.pt
    python -m qacr.evaluate.run --source chartqa --split test --set table_field=gold_table  # gold-table ablation

Zero-shot methods (no training): zs_desc, zs_table, zs_equal, zs_meta, bm25_meta, rrf.
Image-text baselines (need `python -m qacr.encode.clip` first; skipped otherwise), where
"clip" is clip.name from the config:
    zs_clip        query text vs chart image with CLIP (like CLIP-based retrievers such as ChartFinder)
    zs_clip_desc   CLIP image score + description score, each z-scored per query, weight clip.fusion_weight
    rrf_clip_desc  reciprocal rank fusion of zs_clip and zs_desc
Combinations (no training, fixed equal weights, nothing tuned on the test set):
    fuse_desc_meta       description + title/axis views, each z-scored per query, averaged
                         (any views joined by "_": desc, table, meta, clip, e.g. fuse_desc_meta_clip)
    --gates runs/<name>/gate.pt   query-aware fusion of description + image view (qacr.fusion_gate);
                         reported as <name> with its mean alpha; rerank_<name> reranks it
    rerank_<method>      cross-encoder (rerank.model) re-orders the top rerank.top_k charts of <method>,
                         reading each chart's title/axis text + description; e.g. rerank_zs_desc
Each checkpoint is labelled by its gate (sem_only, table_only, fixed, global, query_gate, ...).

Writes results/<name>/summary.md, metrics.json and per_query/<method>.jsonl.
Metrics are broken down by query kind (CRBench precise/fuzzy) and by query type
if data/annotations/crbench_qtypes.csv exists (columns: query_id,qtype).
"""
from __future__ import annotations

import csv
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import base_parser, load_config
from ..data.store import ChartStore, QuerySet
from ..encode.bge import metadata_text
from ..io import load_charts, load_embeddings, load_text_cache, resolve_device
from .metrics import evaluate_rankings, mean_metrics, query_metrics, topk_from_scores
from .scoring import cosine_scorer, mixed_cosine_scorer, model_scorer, rrf_from_tops, zscore_fusion

log = logging.getLogger(__name__)
ZERO_SHOT = ["zs_desc", "zs_table", "zs_equal", "zs_meta", "bm25_meta", "rrf"]
IMAGE_METHOD = re.compile(r"^(zs|rrf)_([a-z0-9]+)(_desc)?$")
TEXT_VIEWS = {"desc", "table", "equal", "meta"}


def image_methods(name: str) -> list[str]:
    return [f"zs_{name}", f"zs_{name}_desc", f"rrf_{name}_desc"]


def image_text_vectors(cfg, source, name, store: ChartStore, queries: QuerySet):
    """CLIP-style query and image vectors aligned with the store/query order, or None if not encoded."""
    img = load_embeddings(cfg, source, f"{name}_image")
    qry = load_embeddings(cfg, source, f"{name}_query")
    if img is None or qry is None:
        return None
    (img_ids, img_emb), (q_ids, q_emb) = img, qry
    i_ix = {c: i for i, c in enumerate(img_ids)}
    q_ix = {q: i for i, q in enumerate(q_ids)}
    Hc = np.zeros((len(store), img_emb.shape[1]), np.float32)
    Hq = np.zeros((len(queries), q_emb.shape[1]), np.float32)
    miss_c = miss_q = 0
    for r, cid in enumerate(store.ids):
        if cid in i_ix:
            Hc[r] = img_emb[i_ix[cid]]
        else:
            miss_c += 1
    for r, qid in enumerate(queries.ids):
        if qid in q_ix:
            Hq[r] = q_emb[q_ix[qid]]
        else:
            miss_q += 1
    if miss_c or miss_q:
        log.warning("%s: %d charts and %d queries have no %s vectors (they score 0)",
                    source, miss_c, miss_q, name)
    return Hq, Hc


def bm25_scorer(cfg, source, store: ChartStore, queries: QuerySet):
    from rank_bm25 import BM25Okapi

    charts = {c["chart_id"]: c for c in load_charts(cfg, source)}
    transcriptions = load_text_cache(cfg, source, "qwen_metadata", "text")
    docs = [metadata_text(charts[cid], transcriptions.get(cid)).lower().split() or ["<empty>"] for cid in store.ids]
    bm25 = BM25Okapi(docs)

    def score_fn(s, e):
        import torch
        return torch.as_tensor(np.stack([bm25.get_scores(t.lower().split()) for t in queries.texts[s:e]]))
    return score_fn


def load_qtypes(path) -> dict[str, str]:
    path = Path(path)
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["query_id"]: r["qtype"] for r in csv.DictReader(f) if r.get("qtype")}


def group_eval(score_fn, queries: QuerySet, chunk: int = 256) -> list[dict | None]:
    """Rank each query's 5 look-alike charts (CRBench groups) by the method's scores.

    Ties are broken against the relevant chart, so a method that scores every
    candidate the same cannot win just because the target happens to come first.
    """
    out: list[dict | None] = []
    for s in range(0, len(queries), chunk):
        e = min(s + chunk, len(queries))
        S = np.asarray(score_fn(s, e))
        for r, i in enumerate(range(s, e)):
            cands = queries.candidates[i]
            if not cands:
                out.append(None)
                continue
            rel = queries.relevance[i]
            order = sorted(cands, key=lambda c: (-float(S[r, c]), rel.get(c, 0) > 0))
            m = query_metrics(order, rel, ks=(1,), ndcg_k=len(cands))
            # groups can hold 4-6 distinct charts, so use one name for nDCG over the whole group
            m["ndcg"] = m.pop(f"ndcg@{len(cands)}")
            m["group_size"] = len(cands)
            out.append(m)
    return out


def grouped(per_query, keys):
    groups = defaultdict(list)
    for q, k in zip(per_query, keys):
        if k:
            groups[k].append(q)
    return {k: mean_metrics(v) | {"n": len(v)} for k, v in sorted(groups.items())}


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = base_parser("Evaluate retrieval methods")
    parser.add_argument("--source", default=None, help="defaults to sources.eval (crbench)")
    parser.add_argument("--split", default=None, help="defaults to all charts of the source")
    parser.add_argument("--methods", nargs="*", default=None,
                        help=f"zero-shot methods from {ZERO_SHOT} plus zs_clip, zs_clip_desc, rrf_clip_desc "
                             "(default: all of them; CLIP ones are skipped if not encoded)")
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--gates", nargs="*", default=[],
                        help="query-aware fusion gates (runs/<name>/gate.pt from qacr.fusion_gate); "
                             "each becomes a method named after its folder, usable as rerank_<name> too")
    parser.add_argument("--name", default=None, help="results subfolder name")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    source = args.source or cfg.sources.eval
    device = resolve_device(cfg.train.device)
    ks, nk, depth = cfg.eval.ks, cfg.eval.ndcg_k, cfg.eval.depth

    store = ChartStore(cfg, [source], args.split, table_field=cfg.get("table_field", "table"))
    queries = QuerySet(cfg, [source], args.split, store)
    log.info("%s: %d queries over %d charts", source, len(queries), len(store))
    qtypes = load_qtypes(cfg.eval.qtype_file)

    clip_cfg = cfg.get("clip") or cfg.get("siglip2") or {}
    rr_cfg = cfg.get("rerank") or {}
    methods = list(args.methods) if args.methods is not None else ZERO_SHOT + image_methods(clip_cfg.get("name", "clip"))
    image_vecs = {}  # clip.name -> (Hq, Hc) or None
    has_groups = any(c for c in queries.candidates)
    tops, fns = {}, {}
    runs = {}  # method -> (top, alphas or None, group results or None)

    def image_pair(name):
        if name not in image_vecs:
            image_vecs[name] = image_text_vectors(cfg, source, name, store, queries)
        return image_vecs[name]

    def top_of(m, fn):
        if m not in tops:
            tops[m] = topk_from_scores(fn, len(queries), depth)
        return tops[m]

    def view_scorer(v):
        """Single-view zero-shot scorer: desc, table, meta or an image tag such as clip; None if missing."""
        if v == "desc":
            return cosine_scorer(queries.H, store.H_sem)
        if v == "table":
            return cosine_scorer(queries.H, store.H_tab)
        if v == "meta":
            return cosine_scorer(queries.H, store.H_meta) if np.abs(store.H_meta).sum() else None
        pair = image_pair(v)
        return cosine_scorer(*pair) if pair is not None else None

    def scorer(m):
        """Score function for a zero-shot method name, or None if its inputs are missing."""
        if m in fns:
            return fns[m]
        fn = None
        im = IMAGE_METHOD.match(m)
        if m.startswith("fuse_"):
            views = m[len("fuse_"):].split("_")
            parts = [view_scorer(v) for v in views]
            if all(p is not None for p in parts):
                fn = zscore_fusion(parts, [1.0 / len(parts)] * len(parts))
            else:
                log.warning("%s: some views are missing for %s; skipping", m, source)
        elif im and im.group(2) not in TEXT_VIEWS:
            kind, name, with_desc = im.group(1), im.group(2), bool(im.group(3))
            img_fn = view_scorer(name)
            if img_fn is None:
                log.warning("no %s vectors for %s (run qacr.encode.clip --source %s); skipping %s",
                            name, source, source, m)
            elif kind == "zs" and not with_desc:
                fn = img_fn
            elif kind == "zs":
                w = float(clip_cfg.get("fusion_weight", 0.5))
                fn = zscore_fusion([img_fn, view_scorer("desc")], [w, 1 - w])
            elif with_desc:
                fn = rrf_from_tops([top_of(f"zs_{name}", img_fn), top_of("zs_desc", view_scorer("desc"))],
                                   len(store))
            else:
                raise ValueError(f"unknown method {m}; did you mean rrf_{name}_desc?")
        elif m in ("zs_desc", "zs_table", "zs_meta"):
            fn = view_scorer(m[3:])
            if fn is None:
                log.warning("no metadata vectors for %s; skipping %s", source, m)
        elif m == "zs_equal":
            fn = mixed_cosine_scorer(queries.H, store.H_sem, store.H_tab, 0.5)
        elif m == "bm25_meta":
            fn = bm25_scorer(cfg, source, store, queries)
        elif m == "rrf":
            fn = rrf_from_tops([top_of("zs_desc", view_scorer("desc")), top_of("zs_table", view_scorer("table"))],
                               len(store))
        else:
            raise ValueError(f"unknown method {m}")
        fns[m] = fn
        return fn

    gate_alpha = {}  # fusion gate label -> alpha function
    for path in args.gates:
        from ..fusion_gate import gate_scorer, load_gate
        gate, gck = load_gate(path, device)
        pair = image_pair(gck["image"])
        label = Path(path).parent.name
        if pair is None:
            log.warning("no %s vectors for %s; skipping gate %s", gck["image"], source, label)
            continue
        fns[label], gate_alpha[label] = gate_scorer(gate, queries.H, store.H_sem, pair[0], pair[1], device)
        if label not in methods:
            methods.insert(0, label)

    cross, chart_docs = None, None
    for m in methods:
        if m.startswith("rerank_"):
            base = m[len("rerank_"):]
            base_fn = scorer(base)
            if base_fn is None:
                continue
            if cross is None:
                from .rerank import CrossEncoder, chart_texts
                cross = CrossEncoder(rr_cfg.get("model", "BAAI/bge-reranker-v2-m3"), cfg.train.device,
                                     int(rr_cfg.get("max_length", 512)), int(rr_cfg.get("batch_size", 32)))
                chart_docs = chart_texts(cfg, source, store.ids, tuple(rr_cfg.get("doc_fields", ["meta", "desc"])))
            from .rerank import pair_score_fn, rerank
            top, pair_scores = rerank(cross, queries.texts, chart_docs, top_of(base, base_fn),
                                      int(rr_cfg.get("top_k", 100)), queries.candidates)
            groups = group_eval(pair_score_fn(pair_scores, len(store)), queries) if has_groups else None
            runs[m] = (top, None, groups)
            continue
        fn = scorer(m)
        if fn is None:
            continue
        alphas = None
        if m in gate_alpha:
            alphas = np.concatenate([gate_alpha[m](s, min(s + 256, len(queries)))
                                     for s in range(0, len(queries), 256)])
        runs[m] = (top_of(m, fn), alphas, group_eval(fn, queries) if has_groups else None)

    if args.checkpoints:
        from ..train import load_model
        for path in args.checkpoints:
            model, ckpt = load_model(path, device)
            label = Path(path).parent.name
            score_fn, alpha_fn = model_scorer(model, queries.H, store, device)
            top = topk_from_scores(score_fn, len(queries), depth)
            alphas = np.concatenate([alpha_fn(s, min(s + 256, len(queries)), top)
                                     for s in range(0, len(queries), 256)])
            runs[label] = (top, alphas, group_eval(score_fn, queries) if has_groups else None)

    out_dir = Path(cfg.paths.results) / (args.name or f"{source}{'_' + args.split if args.split else ''}")
    (out_dir / "per_query").mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for method, (top, alphas, groups) in runs.items():
        overall, per_query = evaluate_rankings(top, queries.relevance, ks, nk)
        kinds = grouped(per_query, queries.kinds)
        types = grouped(per_query, [qtypes.get(q) for q in queries.ids])
        entry = {"overall": overall, "by_kind": kinds, "by_qtype": types}
        if groups is not None:
            done = [g for g in groups if g]
            entry["group"] = mean_metrics(done) | {"n": len(done)}
            entry["group_by_kind"] = grouped([g for g in groups if g], [k for g, k in zip(groups, queries.kinds) if g])
        if alphas is not None:
            entry["alpha_mean"] = float(alphas.mean())
            entry["alpha_by_qtype"] = {t: float(np.mean([a for a, q in zip(alphas, queries.ids) if qtypes.get(q) == t]))
                                       for t in sorted(set(qtypes.values()))}
        all_metrics[method] = entry
        with open(out_dir / "per_query" / f"{method}.jsonl", "w") as f:
            for i, q in enumerate(per_query):
                row = {"query_id": queries.ids[i], "kind": queries.kinds[i], "qtype": qtypes.get(queries.ids[i]),
                       "top10": [store.ids[j] for j in top[i][:10]], **q}
                if alphas is not None:
                    row["alpha"] = float(alphas[i])
                if groups is not None and groups[i] is not None:
                    row["group_top1"] = groups[i]["top1"]
                    row["group_mrr"] = groups[i]["mrr"]
                f.write(json.dumps(row) + "\n")

    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
    cols = [f"recall@{k}" for k in ks] + ["mrr", f"ndcg@{nk}", "top1"]
    show_group = any("group" in e for e in all_metrics.values())
    extra = ["group top1"] if show_group else []
    lines = ["| method | " + " | ".join(cols + extra) + " | alpha |", "|" + "---|" * (len(cols) + len(extra) + 2)]
    for method, e in all_metrics.items():
        vals = [f"{100 * e['overall'][c]:.1f}" for c in cols]
        if show_group:
            vals.append(f"{100 * e['group']['top1']:.1f}" if "group" in e else "-")
        lines.append(f"| {method} | {' | '.join(vals)} | {e.get('alpha_mean', float('nan')):.2f} |")
    if show_group:
        lines.append("\n`group top1`: how often the correct chart ranks first among its 5 look-alike charts "
                     "(chance = 20%).")
    summary = "\n".join(lines)
    (out_dir / "summary.md").write_text(summary + "\n")
    print(summary)
    print(f"\nfull results -> {out_dir}")


if __name__ == "__main__":
    main()
